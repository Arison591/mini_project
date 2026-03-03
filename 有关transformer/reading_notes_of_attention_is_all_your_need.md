## Reading Notes : Attention is all Your Need 

本文主要是笔者入门transformer时，读跨时代之作——Attention is all Your Need 的读书笔记，仅供本人学习使用。

Attention is all Your Need 这篇文章主要结构是摘要——导言
——相关工作——模型——实验——讨论，其中我想主要讲讲本文最核心的部分，也就是模型部分的相关内容。

首先我们来看一下transformer的图示，一张非常清晰的图：![alt text](image.png)

那么接下来一步一步看，首先我们会把tokens变成矩阵形式，即通过嵌入层（embedding）和位置编码（positional encoding）实现转换，分别变成query矩阵，Key矩阵，value矩阵，每个矩阵里面的向量维数是固定的d维，在原论文里面是d=512。  
然后来到transformer最重要的部分——Muti-Head Attention，先把d的512分为相同的几份，原论文里面是8份，即head_num=8，这样head_dim=64，在每个head_dim里面，机器学习token的不同特征，最后进行一次整合合并为一个dim（dim=512），这样之后是残差连接（Add & Norm），然后数据会被送到前馈神经网络，简单来说就是一个MLP中，在这里先被放为2064维的向量，接着被激活进行非线性变换以转换成更合适的映射空间，接着转换回512维的向量，接着再一次进行残差连接。以上这些部分是一层hidden layer做的任务，而像这样的hidden layer有n层。这里可以参考一下李宏毅老师的ppt：  ![alt text](image-1.png)
这里需要注意到，embedding和hidden layer的output都是以layer Norm的形式输出的，在transformer中，这种形式通常是三维的，一维是batch，二维是squency，三维是feature，一般来说对应的物理意义是batch对应句子数，而squency对应的是词的数量，而feature则是特征，像这里的feature是一个512维的向量。一般来说传统的神经网路是沿着feature进行切割，而transformer则是按照batch切割，即参与运算的是词和feature组成的矩阵。  
然后接着深入，我们可以看到transformer是有3个attention的，input经过第一个attention层，然后输出可以看到是两个，对应的是key和value矩阵，分别有m个向量，维度是512维，而右边的output embedding则是通过Masked Muti-Head Attention输出了一个query矩阵，这样之后三个矩阵重复上两段的内容最后输出。  
这里特别注意到上一段的Attention机制是一个masked attention，这是因为在做输出预测的时候是不能够看到全局的，这个变化其实也很简单，就是我们处理时将未处理的序列置为负无穷，这样softmax之后就相当于置零了。  
关于attention的具体实现，在我的 attention入门.ipynb 这个文件里面有实现，这里不赘述了。  
不能不提的还有一点就是这里面的位置编码（positional encoding），在embedding之后，我们无法保证序列的顺序性，attention机制里面是不区分位置的，这就需要在embedding之后加入位置变慢，相当于位置编码是B变换，而embedding是A矩阵，那么总变换就是X=AB，变换的方式其实也很简洁，把每个token顺序映射到三角函数的x轴，这样之后就可以得到相应的的数值，而不同的三角函数值不尽相同，这样每个token就有着独一无二的序列，代表着位置编码。  
当然以我目前的认知，对理论有一个模糊的认知，但是很多具体的实现还是不知道，比如说右侧的output是怎么得到，初始化的；还有masked attention里面具体的规则还是不清楚，有待研究。除此之外，我感觉在attention运算过程中一系列矩阵运算的形状还有待我的研究。  
到这里差不多notes该接近尾声了，总而言之，一篇伟大的论文。