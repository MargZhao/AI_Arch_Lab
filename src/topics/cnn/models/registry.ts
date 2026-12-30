import { mobile,resnet } from './classifiers.ts'
import { nafnet,scunet } from './restoration.ts'
import { swin } from './swin.ts'
import { yolo } from './yolo.ts'
import type { CnnGraph,ModelInput } from './dag.ts'

const tv='https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/'
export const models={
  resnet:{name:'ResNet50',kind:'纯 CNN',task:'分类',size:224,classes:1000,blocks:'Bottleneck · [3, 4, 6, 3]',path:'RGB → ImageNet logits',focus:'密集 GEMM、投影捷径、残差缓存',source:tv+'resnet.py',version:'torchvision v0.20.1 · ResNet v1.5',build:resnet},
  mobile:{name:'MobileNetV3-Large',kind:'纯 CNN',task:'移动分类',size:224,classes:1000,blocks:'Inverted Residual · SE · Hardswish',path:'RGB → ImageNet logits',focus:'独立通道、短 K、DW/PW 融合',source:tv+'mobilenetv3.py',version:'torchvision v0.20.1 · Large 1.0×',build:mobile},
  yolo:{name:'YOLOv8n',kind:'纯 CNN',task:'目标检测',size:640,classes:80,blocks:'C2f · SPPF · PAN/FPN · DFL',path:'RGB → [B, 4+classes, anchors]',focus:'多尺度分支、Concat、NMS 边界',source:'https://github.com/ultralytics/ultralytics/blob/v8.2.0/ultralytics/cfg/models/v8/yolov8.yaml',version:'Ultralytics v8.2.0 · COCO n',build:yolo},
  nafnet:{name:'NAFNet',kind:'纯 CNN',task:'图像降噪',size:256,classes:3,blocks:'NAFBlock · Gate · SCA · PixelShuffle',path:'Noisy RGB → Clean RGB',focus:'全局规约、高分辨率 Skip、Halo',source:'https://github.com/megvii-research/NAFNet/blob/main/options/test/SIDD/NAFNet-width64.yml',version:'官方 SIDD width64 · [2,2,4,8] / 12 / [2,2,2,2]',build:nafnet},
  swin:{name:'Swin Transformer',kind:'Transformer',task:'分类',size:224,classes:1000,blocks:'Swin-T · W‑MSA · SW‑MSA · Merge',path:'RGB → ImageNet logits',focus:'窗口小矩阵、掩码、布局',source:tv+'swin_transformer.py',version:'torchvision v0.20.1 · Swin-T',build:swin},
  scunet:{name:'SCUNet',kind:'CNN + Transformer',task:'盲降噪',size:256,classes:3,blocks:'Swin‑Conv · U-Net · [4,4,4,4,4,4,4]',path:'Noisy RGB → Clean RGB',focus:'双分支竞争、合并屏障、跨尺度 Skip',source:'https://github.com/cszn/SCUNet/blob/main/main_test_scunet_real_application.py',version:'官方 scunet_color_real_psnr · 64/128/256/512',build:scunet}
} as const
export type ModelId=keyof typeof models
export const modelIds=Object.keys(models) as ModelId[]
export function defaults(id:ModelId):ModelInput {
  const {size,classes}=models[id]
  return {height:size,width:size,batch:1,classes}
}
export function buildModel(id:ModelId,input=defaults(id)):CnnGraph {
  if(![input.height,input.width,input.batch,input.classes].every(Number.isInteger)||input.height<32||input.width<32||input.height>4096||input.width>4096||input.batch<1||input.batch>4||input.classes<1||input.classes>2000)throw Error('H/W 需要在 32–4096，Batch 在 1–4，类别在 1–2000。')
  if(input.batch*input.height*input.width>20_000_000)throw Error('此实验的 Batch × H × W 上限为 20M 像素。')
  return models[id].build(input)
}

