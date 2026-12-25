import gradio as gr
import cv2
import os

from app.pipeline import Extractor


extractor = Extractor()


def extract_label(image, brand_hint):
    if image is None:
        raise gr.Error("Choose an appliance label image first.")

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return extractor.run(image_bgr, brand_hint=(brand_hint or "").strip() or None)


demo = gr.Interface(
    fn=extract_label,
    inputs=[
        gr.Image(type="numpy", label="Appliance label"),
        gr.Textbox(label="Brand hint (optional)", placeholder="LG, Samsung, Whirlpool..."),
    ],
    outputs=gr.JSON(label="Extraction result"),
    title="Appliance Label Extractor",
    description="Upload a label image to extract its model and serial numbers.",
    api_name="extract_label",
)

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=os.getenv("GRADIO_SHARE") == "true",
    )
