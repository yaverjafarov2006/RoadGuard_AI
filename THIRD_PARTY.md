# Credits and distribution notes

- [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) by Deeksha Arya and co-authors, 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The research pipeline selects the Czech subset, converts XML annotations to YOLO boxes and groups images into partitions. The private demonstration uses Czech_001278.jpg from the validation partition and adds detection overlays.
- [Ultralytics](https://github.com/ultralytics/ultralytics) supplies the YOLO tooling and pretrained base models for Team 22’s fine-tuned YOLO11s and YOLO11n. Review the [licensing options](https://www.ultralytics.com/license) for the intended use.
- [Quito YOLOv8s by daros10](https://huggingface.co/daros10/road-damage-yolov8s-quito-mobile/tree/859d0430db758ff68c49c2909cab9dce39a75562) is the external ONNX comparator. The model repository lists AGPL-3.0. Attribute the external model separately from team training.
- [pothole-reporter](https://github.com/coding-parrot/pothole-reporter) and [pothole-detection-yolov8](https://huggingface.co/subhodeepmoitra/pothole-detection-yolov8) informed exploratory comparisons. They are outside the three-model demonstration.
- Runtime components include [PyTorch](https://pytorch.org/), [OpenCV](https://opencv.org/), [ONNX Runtime](https://onnxruntime.ai/), [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/) and [Tailscale](https://tailscale.com/). The source archive does not bundle these packages.

This release assigns no new license to team work. Review applicable notices, source availability and model-use terms with the project owner before distribution or network use. Keep credentials, captures, raw datasets and private runtime packages out of the repository.
