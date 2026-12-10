import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms

BASE_DIR = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0"
MODEL_PATH = os.path.join(BASE_DIR, "protensv_best_model.pth")
META_PATH = os.path.join(BASE_DIR, "output_hex/model_metadata.json")
DATA_DIR = os.path.join(BASE_DIR, "data")

class ProTENSV_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3   = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU()
        self.fc1   = nn.Linear(16 * 4 * 4, 32)
        self.relu4 = nn.ReLU()
        self.fc2   = nn.Linear(32, 10)

def fold_conv_bn(conv, bn):
    with torch.no_grad():
        alpha = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * alpha.view(-1, 1, 1, 1)
        b = bn.bias - bn.running_mean * alpha
        return w, b

def clamp8(v):
    return int(max(-128, min(127, v)))

def requantize(acc_int32, m0, shift_n, relu):
    product = int(acc_int32) * int(m0)
    if shift_n > 0:
        product = (product + (1 << (shift_n - 1))) >> shift_n
    if relu and product < 0:
        product = 0
    return clamp8(product)

def test_hardware_pipeline():
    meta = json.load(open(META_PATH))
    meta_lookup = {lyr['name']: lyr for lyr in meta['layers']}
    model = ProTENSV_CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()

    w1, b1 = fold_conv_bn(model.conv1, model.bn1)
    w2, b2 = fold_conv_bn(model.conv2, model.bn2)
    w3, b3 = fold_conv_bn(model.conv3, model.bn3)
    w4, b4 = model.fc1.weight.detach(), model.fc1.bias.detach()
    w1_hwc = w1.permute(0, 2, 3, 1).contiguous()
    w2_hwc = w2.permute(0, 2, 3, 1).contiguous()
    w3_hwc = w3.permute(0, 2, 3, 1).contiguous()
    w4_hwc = w4.view(32, 16, 4, 4).permute(0, 2, 3, 1).contiguous().view(32, 256)
    w5, b5 = model.fc2.weight.detach(), model.fc2.bias.detach()

    # Quantize weights and biases
    q_params = {}
    for name, w, b in [('conv1', w1_hwc, b1), ('conv2', w2_hwc, b2), ('conv3', w3_hwc, b3), ('fc1', w4_hwc, b4), ('fc2', w5, b5)]:
        m = meta_lookup[name]
        s_in = m['s_in']
        s_w  = m['s_w']
        s_b  = s_in * s_w
        w_int8 = torch.clamp(torch.round(w / s_w), -127, 127).to(torch.int8).numpy()
        b_int32 = torch.round(b / s_b).to(torch.int32).numpy()
        q_params[name] = {
            'w': w_int8, 'b': b_int32,
            'm0': m['m0'], 'shift': m['shift'],
            'relu': (name != 'fc2')
        }

    # Load MNIST digit 7
    test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=transforms.ToTensor())
    for img, label in test_dataset:
        if label == 7:
            img7 = img
            break

    raw_img = torch.clamp(torch.round(img7[0] * 127.0), 0, 127).to(torch.int8).numpy()

    # 1. Prepare Conv1 Bank A (196 rows x 16 bytes)
    bank_a = np.zeros((512, 16), dtype=np.int8)
    for t in range(196):
        oy = t // 14
        ox = t % 14
        pixels = []
        for ky in range(3):
            for kx in range(3):
                iy = 2 * oy - 1 + ky
                ix = 2 * ox - 1 + kx
                if 0 <= iy < 28 and 0 <= ix < 28:
                    pixels.append(int(raw_img[iy, ix]))
                else:
                    pixels.append(0)
        # Pack into Row t
        for p in range(4):
            bank_a[t, p] = pixels[p]        # Quarter 0
        for p in range(4):
            bank_a[t, 4 + p] = pixels[4 + p] # Quarter 1
        bank_a[t, 8] = pixels[8]            # Quarter 2

    # 2. Simulate Conv1 -> Bank B (196 rows x 16 bytes)
    bank_b = np.zeros((512, 16), dtype=np.int8)
    conv1_w = q_params['conv1']['w'].reshape(8, 9) # 8 filters, 9 inputs each
    for t in range(196):
        # 9 inputs from Row t
        in9 = [bank_a[t, 0], bank_a[t, 1], bank_a[t, 2], bank_a[t, 3],
               bank_a[t, 4], bank_a[t, 5], bank_a[t, 6], bank_a[t, 7],
               bank_a[t, 8]]
        for ch in range(8):
            acc = int(q_params['conv1']['b'][ch])
            for k in range(9):
                acc += int(in9[k]) * int(conv1_w[ch, k])
            val = requantize(acc, q_params['conv1']['m0'], q_params['conv1']['shift'], relu=True)
            # Store in lane ch of Row t
            bank_b[t, ch] = val

    # 3. Simulate Conv2 -> Bank A (49 rows x 16 bytes)
    # Bank B has 196 rows. Row 511 is all zero.
    conv2_w = q_params['conv2']['w'].reshape(16, 9, 8) # 16 filters, 9 positions, 8 channels
    for t in range(49):
        oy = t // 7
        ox = t % 7
        for ch in range(16):
            acc = int(q_params['conv2']['b'][ch])
            for p in range(9):
                ky = p // 3
                kx = p % 3
                iy = 2 * oy - 1 + ky
                ix = 2 * ox - 1 + kx
                if 0 <= iy < 14 and 0 <= ix < 14:
                    r = iy * 14 + ix
                    ch_bytes = [bank_b[r, c] for c in range(8)]
                else:
                    ch_bytes = [0] * 8
                for c in range(8):
                    acc += int(ch_bytes[c]) * int(conv2_w[ch, p, c])
            val = requantize(acc, q_params['conv2']['m0'], q_params['conv2']['shift'], relu=True)
            bank_a[t, ch] = val

    # 4. Simulate Conv3 -> Bank B (16 rows x 16 bytes)
    conv3_w = q_params['conv3']['w'].reshape(16, 9, 16) # 16 filters, 9 positions, 16 channels
    for t in range(16):
        oy = t // 4
        ox = t % 4
        for ch in range(16):
            acc = int(q_params['conv3']['b'][ch])
            for p in range(9):
                ky = p // 3
                kx = p % 3
                iy = 2 * oy - 1 + ky
                ix = 2 * ox - 1 + kx
                if 0 <= iy < 7 and 0 <= ix < 7:
                    r = iy * 7 + ix
                    ch_bytes = [bank_a[r, c] for c in range(16)]
                else:
                    ch_bytes = [0] * 16
                for c in range(16):
                    acc += int(ch_bytes[c]) * int(conv3_w[ch, p, c])
            val = requantize(acc, q_params['conv3']['m0'], q_params['conv3']['shift'], relu=True)
            bank_b[t, ch] = val

    # 5. Simulate FC1 -> Bank A (2 rows x 16 bytes)
    # Conv3 output in Bank B: 16 rows x 16 bytes = 256 inputs
    fc1_in = bank_b[:16, :].flatten() # length 256
    fc1_w = q_params['fc1']['w'] # (32, 256)
    fc1_out = np.zeros(32, dtype=np.int8)
    for ch in range(32):
        acc = int(q_params['fc1']['b'][ch])
        for i in range(256):
            acc += int(fc1_in[i]) * int(fc1_w[ch, i])
        fc1_out[ch] = requantize(acc, q_params['fc1']['m0'], q_params['fc1']['shift'], relu=True)

    for i in range(16):
        bank_a[0, i] = fc1_out[i]
        bank_a[1, i] = fc1_out[16 + i]

    # 6. Simulate FC2 -> Bank B (1 row x 10 bytes)
    fc2_in = fc1_out # 32 inputs
    fc2_w = q_params['fc2']['w'] # (10, 32)
    fc2_logits = np.zeros(10, dtype=np.int8)
    for ch in range(10):
        acc = int(q_params['fc2']['b'][ch])
        for i in range(32):
            acc += int(fc2_in[i]) * int(fc2_w[ch, i])
        fc2_logits[ch] = requantize(acc, q_params['fc2']['m0'], q_params['fc2']['shift'], relu=False)

    print("=" * 60)
    print(" HARDWARE PIPELINE SIMULATION RESULTS (Digit 7)")
    print("=" * 60)
    for c in range(10):
        winner = " <--- WINNER" if c == np.argmax(fc2_logits) else ""
        print(f" Class {c:2d} | Logit: {fc2_logits[c]:4d} {winner}")
    print("=" * 60)
    print(f"PREDICTED CLASS: {np.argmax(fc2_logits)} (Expected: 7)")
    print("=" * 60)

if __name__ == '__main__':
    test_hardware_pipeline()
