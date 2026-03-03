import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# ==================== 1. 多头注意力实现 ====================
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, heads=8):
        super(MultiHeadAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        assert (self.head_dim * heads == embed_size), "Embed size must be divisible by heads"
        
        # 线性变换层
        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)
    
    def forward(self, query, key, value, mask=None):
        N = query.shape[0]  # batch size
        query_len, key_len, value_len = query.shape[1], key.shape[1], value.shape[1]
        
        # 重塑输入以应用多头
        query = query.reshape(N, query_len, self.heads, self.head_dim)
        key = key.reshape(N, key_len, self.heads, self.head_dim)
        value = value.reshape(N, value_len, self.heads, self.head_dim)
        
        # 线性变换
        queries = self.queries(query)
        keys = self.keys(key)
        values = self.values(value)
        
        # 计算注意力分数
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
        
        # 应用掩码
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))
        
        # 计算注意力权重
        attention = torch.softmax(energy / (self.embed_size ** (1/2)), dim=3)
        
        # 加权求和
        out = torch.einsum("nhqk,nkhd->nqhd", [attention, values])
        out = out.reshape(N, query_len, self.heads * self.head_dim)
        out = self.fc_out(out)
        
        return out, attention

# ==================== 2. 带注意力的分类模型 ====================
class AttentionClassifier(nn.Module):
    def __init__(self, vocab_size, embed_size, num_classes, heads=8, hidden_size=128):
        super(AttentionClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attention = MultiHeadAttention(embed_size, heads)
        self.fc1 = nn.Linear(embed_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()
    
    def forward(self, x, mask=None):
        # 词嵌入
        embedded = self.embedding(x)
        
        # 自注意力
        attn_output, attention_weights = self.attention(embedded, embedded, embedded, mask)
        
        # 平均池化
        pooled = torch.mean(attn_output, dim=1)
        
        # 分类器
        x = self.fc1(pooled)
        x = self.dropout(x)
        x = self.relu(x)
        x = self.fc2(x)
        
        return x, attention_weights

# ==================== 3. 数据准备 ====================
def prepare_data(max_features=5000, max_len=100):
    # 加载新闻分类数据
    print("Loading data...")
    dataset = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    texts = dataset.data
    labels = dataset.target
    
    # 分割数据
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    # 文本向量化
    vectorizer = CountVectorizer(max_features=max_features, stop_words='english')
    vectorizer.fit(train_texts)
    
    # 将文本转换为序列
    def text_to_sequence(text, max_len):
        words = text.lower().split()
        seq = []
        for word in words:
            if word in vectorizer.vocabulary_:
                seq.append(vectorizer.vocabulary_[word] + 1)  # 0 留作填充
        # 填充或截断
        if len(seq) < max_len:
            seq += [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]
        return seq
    
    # 转换所有文本
    train_sequences = [text_to_sequence(text, max_len) for text in train_texts]
    test_sequences = [text_to_sequence(text, max_len) for text in test_texts]
    
    # 转换为张量
    train_sequences = torch.tensor(train_sequences, dtype=torch.long)
    test_sequences = torch.tensor(test_sequences, dtype=torch.long)
    train_labels = torch.tensor(train_labels, dtype=torch.long)
    test_labels = torch.tensor(test_labels, dtype=torch.long)
    
    # 创建数据加载器
    train_dataset = data.TensorDataset(train_sequences, train_labels)
    test_dataset = data.TensorDataset(test_sequences, test_labels)
    
    train_loader = data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = data.DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    return train_loader, test_loader, vectorizer, len(dataset.target_names)

# ==================== 4. 训练函数 ====================
def train_model(model, train_loader, test_loader, num_epochs=10, lr=0.001):
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练历史
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # 训练循环
        for sequences, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            optimizer.zero_grad()
            outputs, _ = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        # 计算训练指标
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # 验证
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for sequences, labels in test_loader:
                outputs, _ = model(sequences)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        # 计算验证指标
        test_loss = test_loss / len(test_loader)
        test_acc = correct / total
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        
        # 打印结果
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        print("=" * 60)
    
    return train_losses, test_losses, train_accs, test_accs

# ==================== 5. 可视化函数 ====================
def plot_training_history(train_losses, test_losses, train_accs, test_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(test_losses, label='Test Loss')
    ax1.set_title('Loss History')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # 准确率曲线
    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(test_accs, label='Test Acc')
    ax2.set_title('Accuracy History')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('attention_training_history.png')
    plt.show()

# ==================== 6. 主函数 ====================
def main():
    # 超参数
    max_features = 5000
    max_len = 100
    embed_size = 128
    heads = 8
    hidden_size = 256
    num_epochs = 10
    lr = 0.001
    
    # 准备数据
    train_loader, test_loader, vectorizer, num_classes = prepare_data(max_features, max_len)
    vocab_size = len(vectorizer.vocabulary_) + 1  # +1 用于填充符
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Number of classes: {num_classes}")
    
    # 创建模型
    model = AttentionClassifier(vocab_size, embed_size, num_classes, heads, hidden_size)
    print(model)
    
    # 计算模型参数
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    
    # 训练模型
    train_losses, test_losses, train_accs, test_accs = train_model(
        model, train_loader, test_loader, num_epochs, lr
    )
    
    # 可视化训练历史
    plot_training_history(train_losses, test_losses, train_accs, test_accs)
    
    # 保存模型
    torch.save(model.state_dict(), 'attention_classifier.pth')
    print("Model saved to attention_classifier.pth")

# ==================== 7. 测试注意力权重 ====================
def visualize_attention(model, text, vectorizer, max_len=100):
    # 文本预处理
    words = text.lower().split()
    seq = []
    word_list = []
    
    for word in words:
        if word in vectorizer.vocabulary_:
            seq.append(vectorizer.vocabulary_[word] + 1)
            word_list.append(word)
    
    # 填充
    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
        word_list = word_list[:max_len]
    
    # 转换为张量
    sequence = torch.tensor([seq], dtype=torch.long)
    
    # 获取注意力权重
    model.eval()
    with torch.no_grad():
        _, attention = model(sequence)
    
    # 取第一个头的注意力权重
    attention = attention[0, 0].detach().numpy()  # [seq_len, seq_len]
    
    # 可视化
    plt.figure(figsize=(10, 10))
    plt.imshow(attention, cmap='viridis')
    plt.colorbar()
    plt.xticks(range(len(word_list)), word_list, rotation=45, ha='right')
    plt.yticks(range(len(word_list)), word_list)
    plt.title('Attention Weights')
    plt.tight_layout()
    plt.savefig('attention_visualization.png')
    plt.show()

if __name__ == "__main__":
    main()
    
    # 示例：可视化注意力
    # 加载模型
    # model = AttentionClassifier(vocab_size, embed_size, num_classes, heads, hidden_size)
    # model.load_state_dict(torch.load('attention_classifier.pth'))
    # 
    # 测试文本
    # test_text = "I love programming with Python and machine learning"
    # visualize_attention(model, test_text, vectorizer)
