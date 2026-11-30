# Dwarf and Syrian Hamster Detection

This project detects dwarf and Syrian hamsters in video frames and still images. YOLO11s draws a box around each detected hamster and predicts its type.

![Example detections of a Syrian hamster and a dwarf hamster](best%20results/results0.jpg)

The scores show model confidence for this example.

## Model and evaluation

The model was trained on labeled images and exported to OpenVINO for CPU inference. INT8 quantization uses 8-bit numbers for parts of the model.

| Model and split | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s checkpoint on the `data_1229` validation split | 0.607 | 0.854 | 0.737 | 0.518 |

The [saved validation log](train_model_S.ipynb) reports these scores before INT8 export. The notebook also records the export. mAP measures detection quality at different levels of overlap between predicted and labeled boxes.

## Run a prediction locally

From the repository root, install the inference dependencies and run the exported model on a video. Replace `path/to/hamsters.mp4` with your video path.

```sh
python -m pip install ultralytics openvino
yolo predict task=detect model="best results/best_int8_openvino_model_new_4" source="path/to/hamsters.mp4" device=cpu
```

The command prints the folder containing the annotated video. To try a still image, use `best results/originals/4f9db009-hq720.png` as the source. For command options, see the [Ultralytics OpenVINO guide](https://docs.ultralytics.com/integrations/openvino).

## Project files

- [Training notebook](train_model.ipynb) and [experiment script](sweep.py)
- [Exported model and class labels](best%20results/best_int8_openvino_model_new_4)
- [Gradio app source](huggingface/app.py)

## Dependencies by component

To install dependencies for both the training sweep and the Gradio app, run `python -m pip install -r requirements.txt`.

- The training sweep expects an NVIDIA GPU, a CUDA-enabled PyTorch build, and a Weights & Biases account. Supply the training dataset at `data_1223/data.yaml`.
- The Gradio app expects `HF_TOKEN` to download the model. It also loads the image and video samples from the hosted app's `examples/` folder.
