import os
import time
import paramiko
from scp import SCPClient

def deploy_and_test():
    host = "192.168.2.99"
    user = "xilinx"
    pw   = "xilinx"
    remote_dir = "/home/xilinx/jupyter_notebooks"

    bit_path = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.bit"
    hwh_path = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv.hwh"
    driver_path = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv_driver.py"
    nb_path = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv_mnist.ipynb"

    print("Connecting to PYNQ-Z2 board via SSH...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=pw, timeout=10)

    print("Deploying updated files via SCP...")
    with SCPClient(ssh.get_transport()) as scp:
        scp.put(bit_path, f"{remote_dir}/protensv.bit")
        scp.put(hwh_path, f"{remote_dir}/protensv.hwh")
        scp.put(driver_path, f"{remote_dir}/protensv_driver.py")
        scp.put(nb_path, f"{remote_dir}/protensv_mnist.ipynb")

    print("Files deployed successfully! Running silicon golden vector verification...")
    cmd = """echo xilinx | sudo -S env BOARD=Pynq-Z2 XILINX_XRT=/usr PYNQ_PYTHON=python3.10 /usr/local/share/pynq-venv/bin/python3 -u -c '
import sys, os
sys.path.insert(0, "/home/xilinx/jupyter_notebooks")
os.chdir("/home/xilinx/jupyter_notebooks")
from protensv_driver import ProTENSVDriver

driver = ProTENSVDriver("protensv.bit", clock_mhz=12.5)
driver.load_model("output_hex")

print("==================================================================")
print("  ProTENS-V V2.0 Hardware Verification on PYNQ-Z2 Silicon")
print("==================================================================")
passed = 0
for d in range(10):
    hex_file = "output_hex/input_digit%d.hex" % d
    if os.path.exists(hex_file):
        driver.load_image_from_hex(hex_file)
        res = driver.predict()
        match = "PASS" if res["class"] == d else "FAIL"
        if match == "PASS": passed += 1
        print("[%s] Input %d -> Predicted: Digit %d | Score: %+d | Latency: %.3f ms" % (
            match, d, res["class"], res["winning_logit"], res["latency_ms"]
        ))
        print("       Logits: %s" % str(res["logits"]))
print("==================================================================")
print("  TOTAL PASSED: %d / 10" % passed)
print("==================================================================")
'
"""
    stdin, stdout, stderr = ssh.exec_command(cmd)
    print(stdout.read().decode())
    err = stderr.read().decode()
    if err and "password" not in err:
        print("STDERR:", err)
    ssh.close()

if __name__ == "__main__":
    deploy_and_test()
