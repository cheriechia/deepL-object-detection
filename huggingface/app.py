from huggingface_hub import snapshot_download
import gradio as gr
import cv2
from PIL import Image
import tempfile
import os
os.environ["YOLO_CONFIG_DIR"] = "/tmp/Ultralytics"
from ultralytics import YOLO

# ---------------------------
# Load OpenVINO model
# ---------------------------
def load_model(repo_id):
    download_dir = snapshot_download(
        repo_id,
        repo_type="space",
        token=os.environ["HF_TOKEN"]
    )

    print("Repo downloaded to:", download_dir)

    model_path = os.path.join(download_dir, "best_int8_openvino_model_new_4")
    print("Model path:", model_path)
    print("Exists:", os.path.exists(model_path))

    return YOLO(model_path, task="detect")

REPO_ID = "chiaruiqi/nyptest"
detection_model = load_model(REPO_ID)
# detection_model = YOLO("best_int8_openvino_model_new_4", task="detect")
# ---------------------------
# Image inference
# ---------------------------
def predict_image(image, conf=0.5, iou=0.6):
    result = detection_model.predict(image, conf=conf, iou=iou)
    r = result[0]
    img_bgr = r.plot()

    # Collect all detected objects
    labels = []
    if r.boxes is not None and len(r.boxes) > 0:
        for box, cls_id, score in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            labels.append(f"{detection_model.names[int(cls_id)]}: {float(score):.3f}")
    else:
        labels.append("No detections")

    # Output image
    out_pilimg = Image.fromarray(img_bgr[..., ::-1])  # RGB-order PIL image
    # Output text
    text_output = "\n".join(labels)
    
    return out_pilimg, text_output

# ---------------------------
# Video inference
# ---------------------------
def predict_video(video_path, conf=0.5, iou=0.6):
    """
    Run YOLO inference on a video and return:
    - Majority-vote class prediction
    - Average confidence
    - Annotated video file path
    """
    results = detection_model(video_path, stream=True, conf=conf, iou=iou)
    votes_dict = {}

    # Temporary file to save annotated video
    tmpfile = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out = None

    for r in results:
        frame = r.plot()  # annotated frame (BGR)

        # Initialize VideoWriter once
        if out is None:
            h, w, _ = frame.shape
            out = cv2.VideoWriter(
                tmpfile.name,
                cv2.VideoWriter_fourcc(*'mp4v'),
                30,  # fps
                (w, h)
            )

        out.write(frame)

        # Collect predictions
        if r.boxes is not None and len(r.boxes) > 0:
            for cls_id, score in zip(r.boxes.cls, r.boxes.conf):
                cls_id = int(cls_id)
                votes_dict.setdefault(cls_id, []).append(float(score))

    # Release VideoWriter
    if out:
        out.release()

    # Compute average confidence for each class
    if votes_dict:
        labels = [f"{detection_model.names[cls]}: {sum(scores)/len(scores):.3f}" 
                  for cls, scores in votes_dict.items()]
    else:
        labels = ["No detections"]

    text_output = "\n".join(labels)

    return tmpfile.name, text_output


# ---------------------------
# Gradio UI
# ---------------------------
# Load css file
with open("style.css") as f:
    css = f.read()

with gr.Blocks(title="Hamster Detector", css=css) as demo:
    gr.Markdown("## 🐭 Dwarf Hamster / Syrian Hamster 🐹")

    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column(): # Input column
                gr.Markdown("### Input")
                img_input = gr.Image(
                    type="pil", 
                    label="Input Image", 
                    interactive=True, 
                    elem_id="input_img"
                )

                with gr.Row():  
                    with gr.Column(): # 1 Row for all examples
                        gr.Markdown("#### Sample test images")
                        with gr.Row(elem_id="image-samples"):
                            for img_path in [
                                "examples/testimage1.webp",
                                "examples/testimage2.jpg",
                                "examples/testimage3.png",
                                "examples/testimage4.jpg",
                                "examples/testimage5.jpg"
                            ]:
                                with gr.Column(scale=0, min_width=160):
                                    btn = gr.Button("Select")
                                    btn.click(lambda x=img_path: x, [], img_input)
                                    img = gr.Image(type="pil", value=img_path, interactive=False, show_label=False, width=160, buttons=[btn])#, elem_id="vid") #elem_classes="sample-video")
                                    
                    with gr.Column(elem_id="sliders"):
                        gr.Markdown("#### Prediction Settings")
                        conf_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="Confidence Threshold")
                        iou_slider  = gr.Slider(minimum=0.1, maximum=1.0, value=0.6, step=0.05, label="IoU Threshold")
                
                img_btn = gr.Button("Predict")

            with gr.Column(): # Output column
                gr.Markdown("### Output")
                img_out_image = gr.Image(
                    type="pil", 
                    label="Annotated Image", 
                    interactive=True, 
                    elem_id="output_img"
                )
                gr.Markdown("### Results")
                img_out_text = gr.Textbox(label="Detections", lines=4, max_lines=8, interactive=False)
        
        
        img_btn.click(
            predict_image, 
            inputs=[img_input, conf_slider, iou_slider], 
            outputs=[img_out_image, img_out_text]
        )


    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column(): # Input column
                gr.Markdown("### Input")
                vid_input = gr.Video(
                    label="Input Video",  
                    interactive=True, 
                    elem_id="input_vid"
                )

                with gr.Row():  
                    with gr.Column(): # 1 Row for all examples
                        gr.Markdown("#### Sample test videos")
                        with gr.Row(elem_id="video-samples"):
                            for vid_path in [
                                "examples/testvid1.mp4",
                                "examples/testvid2.mp4",
                                "examples/testvid3.mp4",
                                "examples/testvid4.mp4",
                                "examples/testvid5.mp4"
                            ]:
                                with gr.Column(scale=0, min_width=160):
                                    btn = gr.Button("Select")
                                    btn.click(lambda x=vid_path: x, [], vid_input)
                                    vid = gr.Video(value=vid_path, interactive=False, show_label=False, width=160, buttons=[btn])
                                    

                    with gr.Column(elem_id="sliders"):
                        gr.Markdown("#### Prediction Settings")
                        conf_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="Confidence Threshold")
                        iou_slider  = gr.Slider(minimum=0.1, maximum=1.0, value=0.6, step=0.05, label="IoU Threshold")
                
                vid_btn = gr.Button("Predict")

            with gr.Column("Output"): # Output column
                gr.Markdown("### Output")
                vid_out_video = gr.Video(
                    label="Annotated Video",  
                    interactive=True, 
                    elem_id="output_vid"
                )
                gr.Markdown("### Results")
                vid_out_text = gr.Textbox(label="Detections", lines=4, max_lines=8, interactive=False)
            
        vid_btn.click(
            predict_video, 
            inputs=[vid_input, conf_slider, iou_slider],
            outputs=[vid_out_video, vid_out_text]
        )

        
# if __name__ == "__main__":
#     demo.launch()

demo.launch()
