import gradio as gr

from .training_tab import training_ui


def extension__tts_generation_webui():
    training_ui()
    return {
        "package_name": "tts_webui_extension.rvc_training",
        "name": "RVC Training",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.rvc@main#subdirectory=training",
        "description": "Train an RVC voice from your own recordings (runs Applio)",
        "extension_type": "interface",
        "extension_class": "tools",
        "author": "AI Hispano (Applio)",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/IAHispano/Applio",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.rvc/tree/main/training",
        "extension_platform_version": "0.0.1",
    }


if __name__ == "__main__":
    with gr.Blocks(analytics_enabled=False) as demo:
        training_ui()
    demo.launch(server_port=7770)
