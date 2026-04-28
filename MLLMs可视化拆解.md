# MLLMs可视化拆解ideas

1. 替换论文中对于节点展示的评分方法，鼓励跨社区连接的节点
2. 替换简单的基于力的布局计算方法
3. 是否可以不一次找出所有需要移除的节点，每次都给MLLMs展示移除了上一次的节点集的新的网络图像，逐步得出目标节点集？
4. 文章没有明确提出需要标注多少比例的节点，如果标的多了，在部分去区域节点还是会非常密集，如果标记少了MLLMs就没有对比选择的余地了

5. 如果是做网络拆解的话，是否可以先应用之前读的，先移除部分网络边缘节点，让网络更清爽，之后再进行进一步的可视化        **ok  小网络有效果，大规模几乎用**

6. 对于MLLMs找出来的种子集，试一下逐一喂给AI局部放大但也能反应和其他社区关系的图，再让AI搜一轮，然后进行本地搜索？

7. 对于局部节点过于密集的问题，如果他的邻居有x个更高度数的节点，那么就不显示他的序号。若最终序号不足，就按照度数补充     **ok   几乎没用**

   考虑原因


---

### 可视化效果

最初效果（小规模网络）

![karate_im_full_label](E:\MLLMs的网络可视化改进过程\karate_im_full_label.png)

社区识别（大规模网络）

![image-20250723093603388](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723093603388.png)

节点间离散程度控制不佳的图像
![image-20250723093732544](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723093732544.png)

换成Graphviz 'neato' 布局引擎作图

![image-20250723093849811](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723093849811.png)

删除边缘节点
![image-20250723093939374](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723093939374.png)









---

### 复现Facebook上的IM，基本达到论文效果

![image-20250723091951800](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723091951800.png)

![image-20250723092003494](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723092003494.png)







---

### 网络拆解任务较IM任务效果下降明显

文章里说由于MLLMs与可视化工具间缺乏交互通道,当前仅适用于全标签场景，所以**MLLMs在大规模网络下的拆解任务按文中的方法基本处于不可用**的状态

筛除边缘节点的**netscience**网络的拆解结果

![image-20250723091745393](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723091745393.png)

**netscience**网络不筛除边缘节点的效果
                                                                                        ![image-20250723091831940](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723091831940.png)



**Jazz**网络筛除边缘节点效果

![image-20250723093204311](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250723093204311.png)



---

## 消融实验

### 消除边缘节点

![image-20250724094305692](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250724094305692.png)



![image-20250724162352789](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250724162352789.png)





### 把模型从的豆包换成deepseek？ -> 目前只找到了豆包能用api多模态，通义千问文档打不开，后面再试



---

如果邻居有x个更高度数的，就不打标签，作图如下

![image-20250725104319727](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250725104319727.png)

![image-20250725104329720](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250725104329720.png)

**效果很差，推测如下**

1. 论文对于MLLMs的假设是基于人也能理解视觉图像中的各种信息，所以才能通过MLLMs完成各种图任务

   但是到了大规模网络的场景下，人类也难以从如此繁杂的信息中识别关键信息，就本方法而言，先要找到合适的布局方法，就相当于要预准备一组足够优秀的节点供MLLMs挑选，然后MLLM在丢失大量细节的图像上挑选种子集，难以保证可靠性

   ![image-20250725104828378](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250725104828378.png)

   > 这样真的能看出网络的结构吗？

2. 大规模网络下，拆解比例的问题

   如果按照论文中小规模网络的数据复刻，最多移除25%的节点，那么显然标记的节点数需要多于25%，这在大规模网络上必然会造成上图中密密麻麻全是数字看不见网络节点的结果

---

### 想法？

1. **可视化在大规模网络拆解上只能作为启动种子集搜索的引子**，难以作为核心方法来达到拆解效果

2. 《Graph Bayesian Optimization for Multiplex Influence Maximization》中的图贝叶斯优化方法将一个网络映射为一个特征向量，但是拆解问题和IM问题还是有些区别的，如何做自适应基函数回归?参考GDM?

3. 《GraphLLM: Boosting Graph Reasoning Ability of Large Language Model》通过将网络浓缩成一个头，嵌入到LLM前端，增强LLM的图推理能力

   但是这个方法应该是一次训练，同类型的图可用，训练网络的成本可接受?





**想法**

1. **可视化在大规模网络拆解上只能作为启动种子集搜索的引子**，难以作为核心方法来达到拆解效果

2. 《Graph Bayesian Optimization for Multiplex Influence Maximization》中的图贝叶斯优化方法将一个网络映射为一个特征向量，但是拆解问题和IM问题还是有些区别的，如何做自适应基函数回归?参考GDM?

   > 周五想的，周六又感觉好像不行，这篇文章相当于是一个强化版本的GDM？似乎不太能适用到MLLMs的情况下，还需要再看看其他文章

3. 《GraphLLM: Boosting Graph Reasoning Ability of Large Language Model》通过将网络浓缩成一个头，嵌入到LLM前端，增强LLM的图推理能力

   但是这个方法应该是一次训练，同类型的图可用，训练网络的成本可接受?

> 备选但是有点扯的方法
>
> 1. 是否可以不一次找出所有需要移除的节点，每次都给MLLMs展示移除了上一次的节点集的新的网络图像，逐步得出目标节点集？
> 2. 对于MLLMs找出来的种子集，试一下逐一喂给AI局部放大但也能反应和其他社区关系的图，再让AI搜一轮，然后进行本地搜索？

----

![image-20250729091509770](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250729091509770.png)

![image-20250729091420924](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250729091420924.png)

![image-20250729091447460](C:\Users\Administrator\AppData\Roaming\Typora\typora-user-images\image-20250729091447460.png)

