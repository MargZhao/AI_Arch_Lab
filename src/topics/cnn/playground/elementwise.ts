type Row=readonly [string,string,string,string,(x:number)=>string,string,string]
const div=(a:number,b:number)=>Number((a/b).toFixed(4))
const f=(x:number)=>Number(x.toFixed(4))
const vec=(x:number)=>[x,2,3,4]
const list=(x:number[])=>'['+x.map(f).join(', ')+']'
const clip=(x:number)=>Math.max(0,Math.min(6,x))
const soft=(x:number)=>1/(1+Math.exp(-x))
const norm=(x:number)=>{
  const a=vec(x), mean=a.reduce((s,v)=>s+v,0)/4,v=a.reduce((s,v)=>s+(v-mean)**2,0)/4
  return 'μ='+f(mean)+'，σ²='+f(v)+'，Y='+list(a.map(v0=>(v0-mean)/Math.sqrt(v+1e-5)))
}
export const operations:Row[]=[
 ['Max Pooling','窗口内只保留最大响应，用于下采样。','[1,1,2,2] → [1,1,1,1]','y=\\max_i x_i',x=>'max '+list(vec(x))+' = '+Math.max(...vec(x)),'K−1 = 4−1 = 3 比较','VSP · 每窗口和通道独立；通常访存强于算术。'],
 ['Average Pooling','窗口均值用于下采样与平滑。','[1,1,2,2] → [1,1,1,1]','y=(\\sum_i x_i)/K',x=>list(vec(x))+' 的均值 = '+div(x+9,4),'K−1 次加 + 1 乘（倒数常量）= 4','VSP · 每窗口独立；低计算强度。'],
 ['Global Average Pooling','整张 Feature Map 归约为通道描述符。','[1,1,2,2] → [1,1,1,1]','y_c=(\\sum_{h,w}x_{c,h,w})/(HW)',x=>'Channel GAP = '+div(x+9,4),'HW−1 次加 + 1 乘 = 4','VSP · 通道并行，每个通道的空间数据到齐后才出结果。'],
 ['BatchNorm','推理时使用训练得到的均值与方差，可折叠进卷积。','[1,C,H,W] → 同形；γ/β [C]','y=\\gamma (x-\\mu)/\\sqrt{v+\\epsilon}+\\beta',x=>'假设已合成 a=2，b=1，2 × '+x+' + 1 = '+(2*x+1),'2C 参数；推理每元素一乘一加','VSP · 各元素独立；可融合以省外存流量。'],
 ['LayerNorm','用当前行的均值和方差归一化 token。','[1,4] → [1,4]；γ/β [4]','y_i=\\gamma_i (x_i-\\mu)/\\sqrt{v+\\epsilon}+\\beta_i',norm,'2D = 8 参数；每行两次规约及一次 rsqrt，另计向量算术','VSP + SFU · 行间并行；行内需等待规约。'],
 ['ReLU','逐元素阈值，保留正响应。','[1,4] → [1,4]','y=\\max(x,0)',x=>list(vec(x).map(v=>Math.max(0,v))),'4 次比较','VSP · 元素独立、常可融合。'],
 ['ReLU6','上限限定在 6，适合有限量化动态范围。','[1,4] → [1,4]','y=\\mathrm{clip}(x,0,6)',x=>list(vec(x).map(clip)),'2 × 4 = 8 次比较','VSP · 元素独立；低算术强度。'],
 ['SiLU','连续门控，本身与其 Sigmoid 相乘。','[1,4] → [1,4]','y=x/(1+e^{-x})',x=>list(vec(x).map(v=>v*soft(v))),'各 4 次 Exp、Reciprocal、加法和乘法','VSP + SFU · 元素独立；可能受特殊函数吞吐限制。'],
 ['Hardswish','MobileNetV3 使用分段线性门替代 Sigmoid。','[1,4] → [1,4]','y=x\\,\\mathrm{clip}(x+3,0,6)/6',x=>list(vec(x).map(v=>v*clip(v+3)/6)),'5 × 4 = 20 次比较或算术','VSP · 逐元素，通常可融合。'],
 ['Hardsigmoid','用于 SE 的通道权重近似。','[1,4] → [1,4]','y=\\mathrm{clip}(x+3,0,6)/6',x=>list(vec(x).map(v=>clip(v+3)/6)),'4 × 4 = 16 次比较或算术','VSP · 独立无跨元素依赖。'],
 ['Sigmoid','把 logits 转为 [0, 1] 输出。','[1,4] → [1,4]','y=1/(1+e^{-x})',x=>list(vec(x).map(soft)),'各 4 次 Exp、Reciprocal 与加法','SFU + VSP · 可由 LUT 或近似核替代，误差需单独评估。'],
 ['Elementwise Add','将残差、skip 或同尺寸分支相加。','[1,4] + [1,4] → [1,4]','y=a+b',x=>list(vec(x).map((v,i)=>v+i)),'E = 4 次加','VSP · 等待两路输入，元素间独立；通常低算术强度。'],
 ['Elementwise Mul','实现逐元素或广播门控。','[1,4] × [1,4] → [1,4]','y=a\\odot b',x=>list(vec(x).map((v,i)=>v*i)),'E = 4 次乘','VSP · 等两路输入；计入低算术强度。'],
 ['Split / Concat','按轴切分与拼接分支。','[1,4] → 2 × [1,2] → [1,4]','Y=\\mathrm{concat}(X[:2],X[2:])',x=>list(vec(x))+' → '+list(vec(x).slice(0,2))+' 与 [3,4] → '+list(vec(x)),'0 MAC，4 个元素视图或拷贝','AGU · 拼接等所有输入，能否免写取决于 stride 和消费者。'],
 ['Nearest Upsample','将低分辨率特征复制到高分辨率。','[1,1,2,2] → [1,1,4,4]','Y_{i,j}=X_{\\lfloor i/2\\rfloor,\\lfloor j/2\\rfloor}',x=>'第一行 '+list([x,x,2,2])+'，下一行重复。','0 MAC，16 个目标地址','AGU · 输出位置独立，输入可复用，通常由布局和带宽决定。'],
 ['PixelShuffle','把通道中的子像素重排到空间。','[1,4,1,1] → [1,1,2,2]','Y_{c,2h+i,2w+j}=X_{4c+2i+j,h,w}',x=>list([x,2])+' / [3,4]','0 MAC，4 个地址映射','AGU · 单射，布局或融合方式决定流量。'],
 ['Window Partition / Reverse','将二维网格分窗，再还原空间坐标。','[1,4,4,1] → [4,4,1] → 原形','Y_{w,t}=X_{\\mathrm{index}(w,t)}',x=>'左上窗口按行展平 = '+list([x,1,4,5])+'；逆映射放回左上。','0 MAC，16 个元素的布局映射','AGU · 窗口可并行；Shift 添加循环地址变换。']
]

