# 新增专题与维护图源

1. 在 `src/topics/` 下为新专题创建目录，编写专题页面、固定图形布局、模型配置和可验证引用。
2. 基于共享 TensorSpec 与 OperatorSpec 定义稳定的算子和输出 Tensor ID。从输入配置派生 shape，再调用共享 schedule。公共 Timeline、Inspector、Diagram、Hardware Panel 和 References 接收入参并独立渲染。
3. 在 `src/app/topic-registry.ts` 将专题 mount 函数注册到独立路由。ViT 与 DiT 分别示范了如何用共享组件提供独立专题。
4. 更新测试，执行 `npm test`、`npm run diagrams`、`npm run build` 和 `npm run test:browser`。

## 图形资产

各专题的 `diagrams/layouts.ts` 保存网页的固定坐标和走线。导出脚本使用同一份 Diagram 模型生成 Draw.io 的节点 ID、边、固定折点与标签，以及独立 SVG。Draw.io 文件可在 diagrams.net / Desktop 中编辑。若用编辑器试排版，将坐标和走线改动同步到布局模块，再重新生成两种文件，保持语义和配置一致。

