import json

nb_path = 'C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv_mnist.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Reconstruct Cell 5 with clean syntax and indentation
cell_5_code = '''import io, base64
from PIL import Image

canvas_html = \'\'\'
<div style="display:flex; flex-direction:column; align-items:center; background:#181c24; padding:20px; border-radius:12px; color:#fff; font-family:sans-serif; width:340px; box-shadow:0 8px 24px rgba(0,0,0,0.5);">
    <h3 style="margin-top:0; color:#4fc3f7;">ProTENS-V Digit Pad</h3>
    <canvas id="drawCanvas" width="280" height="280" style="background:#000; border:2px solid #4fc3f7; border-radius:8px; cursor:crosshair;"></canvas>
    <div style="margin-top:14px; display:flex; gap:12px;">
        <button id="clearBtn" style="padding:9px 18px; border:none; border-radius:6px; background:#e53935; color:#fff; font-weight:bold; cursor:pointer;">Clear</button>
        <button id="inferBtn" style="padding:9px 18px; border:none; border-radius:6px; background:#43a047; color:#fff; font-weight:bold; cursor:pointer;">Classify on FPGA</button>
    </div>
</div>
<script>
    var canvas = document.getElementById('drawCanvas');
    var ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    var drawing = false;
    function getPos(e) {
        var rect = canvas.getBoundingClientRect();
        return { x: (e.clientX || (e.touches && e.touches[0].clientX)) - rect.left, y: (e.clientY || (e.touches && e.touches[0].clientY)) - rect.top };
    }
    function startDraw(e) { drawing = true; ctx.beginPath(); var p = getPos(e); ctx.moveTo(p.x, p.y); }
    function draw(e) {
        if (!drawing) return;
        var p = getPos(e);
        ctx.lineWidth = 20;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#ffffff';
        ctx.lineTo(p.x, p.y);
        ctx.stroke();
    }
    function endDraw() { drawing = false; }
    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', endDraw);
    canvas.addEventListener('touchstart', function(e){ startDraw(e); e.preventDefault(); });
    canvas.addEventListener('touchmove', function(e){ draw(e); e.preventDefault(); });
    canvas.addEventListener('touchend', endDraw);
    document.getElementById('clearBtn').onclick = function() {
        ctx.fillRect(0, 0, canvas.width, canvas.height);
    };
    document.getElementById('inferBtn').onclick = function() {
        var dataUrl = canvas.toDataURL('image/png');
        var kernel = IPython.notebook.kernel;
        kernel.execute("process_canvas_image('" + dataUrl + "')");
    };
</script>
\'\'\'

inference_display = widgets.Output()

def process_canvas_image(data_url):
    try:
        header, encoded = data_url.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        resample_mode = getattr(getattr(Image, 'Resampling', Image), 'BILINEAR', Image.BILINEAR if hasattr(Image, 'BILINEAR') else 2)
        img = Image.open(io.BytesIO(img_bytes)).convert('L').resize((28, 28), resample_mode)
        arr = np.array(img, dtype=np.float32)
        
        # Standard MNIST Normalization & Centering
        active_rows = np.where(arr > 30.0)[0]
        active_cols = np.where(arr > 30.0)[1]
        if len(active_rows) > 0 and len(active_cols) > 0:
            ymin, ymax = active_rows.min(), active_rows.max() + 1
            xmin, xmax = active_cols.min(), active_cols.max() + 1
            crop = arr[ymin:ymax, xmin:xmax]
            crop_img = Image.fromarray(crop.astype(np.uint8))
            w, h = crop_img.size
            new_w = 20 if w > h else max(1, int(round(w * 20.0 / h)))
            new_h = max(1, int(round(h * 20.0 / w))) if w > h else 20
            crop_resized = crop_img.resize((new_w, new_h), resample_mode)
            canvas_centered = np.zeros((28, 28), dtype=np.float32)
            sy = (28 - new_h) // 2
            sx = (28 - new_w) // 2
            canvas_centered[sy : sy + new_h, sx : sx + new_w] = np.array(crop_resized, dtype=np.float32)
            norm_arr = canvas_centered
        else:
            norm_arr = arr
        int8_img = np.clip(np.round((norm_arr / 255.0) * 127.0), 0, 127).astype(np.int8)
        
        # Stream image to FPGA Activation RAM and run hardware inference
        driver.load_image(int8_img)
        result = driver.predict()
        
        pred_class = result['class']
        logits = result['logits']
        min_val = min(logits.values())
        max_val = max(logits.values())
        val_range = max(1, max_val - min_val)
        
        # Build 10-Class Horizontal Bar Chart HTML
        chart_rows = ''
        for d in range(10):
            score = logits[d]
            pct = max(6, int(((score - min_val) / val_range) * 100))
            if d == pred_class:
                bar_bg = '#4caf50'
                badge = ' <span style="background:#2e7d32; color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; font-weight:bold;">WINNER</span>'
                text_color = '#69f0ae'
            else:
                bar_bg = '#1e88e5'
                badge = ''
                text_color = '#b0bec5'
                
            chart_rows += f\'\'\'
            <div style="display:flex; align-items:center; margin:4px 0; font-size:13px;">
                <div style="width:60px; font-weight:bold; color:{text_color};">Digit {d}{badge}</div>
                <div style="flex:1; background:#263238; border-radius:4px; height:18px; margin:0 8px; overflow:hidden;">
                    <div style="background:{bar_bg}; width:{pct}%; height:100%; border-radius:4px; transition:width 0.3s;"></div>
                </div>
                <div style="width:45px; text-align:right; font-family:monospace; color:{text_color}; font-weight:bold;">{score:+d}</div>
            </div>
            \'\'\'
        
        with inference_display:
            inference_display.clear_output()
            display(HTML(f\'\'\'
            <div style="background:#10141d; border:2px solid #4caf50; border-radius:12px; padding:18px; width:380px; color:#fff; font-family:sans-serif; margin-top:10px; box-shadow:0 8px 24px rgba(0,0,0,0.6);">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:12px; color:#90a4ae; text-transform:uppercase; letter-spacing:1px;">FPGA Prediction</div>
                        <div style="font-size:52px; font-weight:bold; color:#ffeb3b; line-height:1.1;">Digit {pred_class}</div>
                    </div>
                    <div style="text-align:right; font-size:12px; color:#b0bec5;">
                        Latency: <b style="color:#4fc3f7;">{result[\'latency_ms\']} ms</b><br>
                        Cycles: <b style="color:#fff;">{result[\'cycles\']}</b><br>
                        Winning Score: <b style="color:#69f0ae;">{result[\'winning_logit\']}</b>
                    </div>
                </div>
                <hr style="border:0; border-top:1px solid #37474f; margin:12px 0 10px 0;">
                <div style="font-size:11px; color:#78909c; text-transform:uppercase; font-weight:bold; margin-bottom:8px;">10-Class Logit Distribution (Hardware ArgMax)</div>
                {chart_rows}
            </div>
            \'\'\'))
    except Exception as e:
        import traceback
        with inference_display:
            inference_display.clear_output()
            display(HTML(f\'<div style="background:#3e1f1f; color:#ff8a80; padding:12px; border-radius:8px;"><b>Execution Error:</b><pre>{traceback.format_exc()}</pre></div>\'))

display(HTML(canvas_html))
display(inference_display)
'''

compile(cell_5_code, '<cell_5>', 'exec')
print('SUCCESS: Syntax validation passed!')

# Store back into notebook
nb['cells'][5]['source'] = [line + '\n' for line in cell_5_code.split('\n')]
# Remove the trailing newline on the last line
if nb['cells'][5]['source']:
    nb['cells'][5]['source'][-1] = nb['cells'][5]['source'][-1].rstrip('\n')

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Notebook updated successfully!')
