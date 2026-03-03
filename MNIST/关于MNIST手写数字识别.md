## *框架*  
  1.导入包 ：    
*torch*    
*torch.utils.data.Dataloader*（用于数据处理，定义batch_size）     
*torchvision*（用于灰度图的转换）  
*torchvision.datasets*（用于导入MINST数据库）   
*matplotlib.pyplot*（用于绘图显示图像）
   
2.定义隐藏层：通过定义类，来构建函数最后完成全连接层的构建，接着构建向前传播，完成神经层的构建
``` py
class Net(toch.nn.Moudle) :
    def __init__(self):
        super().__init__
        self.fuc1=torch.nn.linear(64*64,64)
        self...

    def forward(self,x):
        x=torch.nn.functional.relu(self.fuc1(x))
        ...
        x=torch.nn.functional.log_softmax(self.fuc4(x)) 
        *找最大概率值*
        return x
``` 
3.下载数据：MNIST库  
```python
def getloader(is_train):
    to_tensor = transforms.Compose([transforms.ToTensor()])
    data_set = MNIST("",is_train,transform=to_tensor,download=True)
    return DownLoader(data_set,batch_size=15,shuffle=True)
    *固定格式，记住即可*
```
4.评估准确率的评估函数：
```python
def evaluate(test_set,net):
    correct=0
    total=0
    with torch.no_grad():
        for(x,y) in test_data:
            outputs=net.forward(x.view(-1,28*28))
            for i,output in enumerate(outputs):
                if torch.argmax(output)==y[i]
                correct+=1
            total+=1
    return correct/total
```
5.main函数：  
main函数主要分为一下几个模块：1.定义trained untrained 数据2.定义·网络·3.定义优化器torch.optim.Adam(item.parameters(),lr=...)4.两轮训练 5.最后绘图输出

下面接下来讲一讲训练里面的5步走：  
1.梯度清零：net.zero_grad()  
2.前向传播：output = net.forward(x.view(-1,...))
3.loss计算loss=torch.nn.functional.nll_loss(output,y)
4.loss,backward()
5.optimizer.step()梯度更新

值得注意的是，绘图输出部分：  
见下：
``` python
for (n, (x, _)) in enumerate(test_data):
    if n > 2:
    break
    predict = torch.argmax(net.forward(x[0].view(-1, 28*28)))
    plt.figure(n)
    plt.imshow(x[0].view(28, 28))
    plt.title("prediction: " + str(int(predict)))
plt.show()

```




