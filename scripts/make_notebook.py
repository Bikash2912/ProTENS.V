import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# ProTENS-V V2.0: Hardware Accelerated Inference on PYNQ-Z2\n",
                "\n",
                "This interactive Jupyter Notebook demonstrates end-to-end edge AI execution on the **PYNQ-Z2** (Xilinx Zynq-7000 XC7Z020):\n",
                "- **Processing System (ARM Cortex-A9 Linux)**: Handles user interaction, camera/drawing preprocessing, and INT8 quantization.\n",
                "- **Programmable Logic (FPGA)**: The 4-Core ProTENS-V V2.0 Systolic Accelerator computes 5 CNN layers autonomously in **1.45 ms**.\n",
                "- **Hardware ArgMax**: Outputs the predicted digit directly via AXI4-Lite registers without CPU post-processing."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from protensv_driver import ProTENSVDriver\n",
                "import numpy as np\n",
                "\n",
                "# Initialize the ProTENS-V Bitstream Overlay\n",
                "driver = ProTENSVDriver('protensv.bit')\n",
                "print('Accelerator ready on PYNQ-Z2!')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Test 1: Run Baseline Inference\n",
                "Execute the model on the pre-loaded digit in on-chip memory."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "res = driver.predict()\n",
                "print('=' * 45)\n",
                "print(f\">>> FPGA PREDICTED CLASS: Digit {res['class']}\")\n",
                "print(f\">>> Hardware Latency:    {res['latency_ms']} ms ({res['cycles']} cycles @ 100MHz)\")\n",
                "print(f\">>> Winning Logit Score:  {res['winning_logit']}\")\n",
                "print('=' * 45)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Test 2: Interactive Real-Time Canvas\n",
                "Draw any digit (0-9) inside the box below and click **Classify on FPGA**!"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import ipywidgets as widgets\n",
                "from IPython.display import display, HTML\n",
                "import io, base64\n",
                "from PIL import Image\n",
                "\n",
                "canvas_html = '''\n",
                "<div style=\"display:flex; flex-direction:column; align-items:center; background:#1e1e24; padding:20px; border-radius:12px; color:#fff; font-family:sans-serif; width:340px;\">\n",
                "    <h3 style=\"margin-top:0; color:#4fc3f7;\">ProTENS-V Digit Pad</h3>\n",
                "    <canvas id=\"drawCanvas\" width=\"280\" height=\"280\" style=\"background:#000; border:2px solid #4fc3f7; border-radius:8px; cursor:crosshair;\"></canvas>\n",
                "    <div style=\"margin-top:12px; display:flex; gap:10px;\">\n",
                "        <button id=\"clearBtn\" style=\"padding:8px 16px; border:none; border-radius:6px; background:#f44336; color:#fff; font-weight:bold; cursor:pointer;\">Clear</button>\n",
                "        <button id=\"inferBtn\" style=\"padding:8px 16px; border:none; border-radius:6px; background:#4caf50; color:#fff; font-weight:bold; cursor:pointer;\">Classify on FPGA</button>\n",
                "    </div>\n",
                "</div>\n",
                "<script>\n",
                "    var canvas = document.getElementById('drawCanvas');\n",
                "    var ctx = canvas.getContext('2d');\n",
                "    ctx.fillStyle = '#000000';\n",
                "    ctx.fillRect(0, 0, canvas.width, canvas.height);\n",
                "    var drawing = false;\n",
                "    function getPos(e) {\n",
                "        var rect = canvas.getBoundingClientRect();\n",
                "        return { x: (e.clientX || (e.touches && e.touches[0].clientX)) - rect.left, y: (e.clientY || (e.touches && e.touches[0].clientY)) - rect.top };\n",
                "    }\n",
                "    function startDraw(e) { drawing = true; ctx.beginPath(); var p = getPos(e); ctx.moveTo(p.x, p.y); }\n",
                "    function draw(e) {\n",
                "        if (!drawing) return;\n",
                "        var p = getPos(e);\n",
                "        ctx.lineWidth = 20;\n",
                "        ctx.lineCap = 'round';\n",
                "        ctx.strokeStyle = '#ffffff';\n",
                "        ctx.lineTo(p.x, p.y);\n",
                "        ctx.stroke();\n",
                "    }\n",
                "    function endDraw() { drawing = false; }\n",
                "    canvas.addEventListener('mousedown', startDraw);\n",
                "    canvas.addEventListener('mousemove', draw);\n",
                "    canvas.addEventListener('mouseup', endDraw);\n",
                "    canvas.addEventListener('touchstart', function(e){ startDraw(e); e.preventDefault(); });\n",
                "    canvas.addEventListener('touchmove', function(e){ draw(e); e.preventDefault(); });\n",
                "    canvas.addEventListener('touchend', endDraw);\n",
                "    document.getElementById('clearBtn').onclick = function() {\n",
                "        ctx.fillRect(0, 0, canvas.width, canvas.height);\n",
                "    };\n",
                "    document.getElementById('inferBtn').onclick = function() {\n",
                "        var dataUrl = canvas.toDataURL('image/png');\n",
                "        var kernel = IPython.notebook.kernel;\n",
                "        kernel.execute(\"process_canvas_image('\" + dataUrl + \"')\");\n",
                "    };\n",
                "</script>\n",
                "'''\n",
                "\n",
                "out_display = widgets.Output()\n",
                "\n",
                "def process_canvas_image(data_url):\n",
                "    header, encoded = data_url.split(',', 1)\n",
                "    img_bytes = base64.b64decode(encoded)\n",
                "    img = Image.open(io.BytesIO(img_bytes)).convert('L').resize((28, 28))\n",
                "    arr = np.array(img, dtype=np.float32)\n",
                "    # Standard MNIST normalization & INT8 quantization\n",
                "    norm = (arr / 255.0 - 0.1307) / 0.3081\n",
                "    int8_img = np.clip(np.round(norm * 16.0), -128, 127).astype(np.int8)\n",
                "    \n",
                "    # Send to FPGA and execute inference\n",
                "    driver.load_image(int8_img)\n",
                "    result = driver.predict()\n",
                "    \n",
                "    with out_display:\n",
                "        out_display.clear_output()\n",
                "        display(HTML(f'''\n",
                "        <div style=\"background:#121826; border:2px solid #4caf50; border-radius:10px; padding:16px; width:340px; color:#fff; font-family:sans-serif; text-align:center;\">\n",
                "            <h2 style=\"margin:0; color:#4caf50;\">FPGA Prediction</h2>\n",
                "            <div style=\"font-size:64px; font-weight:bold; color:#ffeb3b; margin:10px 0;\">{result['class']}</div>\n",
                "            <div style=\"font-size:14px; color:#aaa;\">\n",
                "                Hardware Latency: <b>{result['latency_ms']} ms</b> ({result['cycles']} cycles)<br>\n",
                "                Winning Logit: <b>{result['winning_logit']}</b>\n",
                "            </div>\n",
                "        </div>\n",
                "        '''))\n",
                "\n",
                "display(HTML(canvas_html))\n",
                "display(out_display)"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(r'c:\Users\bikas\Downloads\temp\ProTENS-V_V3.0\pynq\protensv_mnist.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
print('Generated protensv_mnist.ipynb successfully!')
