---
title: Mayaku Street (In-Browser INT8)
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Private in-browser INT8 detection, masks and face/plate blur
models:
- enazif/mayaku-n-det-street
- enazif/mayaku-n-seg-street
- enazif/mayaku-m-det-street
- enazif/mayaku-m-seg-street
tags:
- mayaku
- int8
- onnxruntime-web
- webgpu
- object-detection
- instance-segmentation
- privacy
---

Run Mayaku's INT8 street detectors and segmenters **100% locally inside your browser** via
`onnxruntime-web` and Mayaku's standalone zero-dependency decoder (`deploy/web/mayaku_decode.ts`).
No images or webcam frames ever leave your device.
