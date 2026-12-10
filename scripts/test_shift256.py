import paramiko
from scp import SCPClient

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('192.168.2.99', username='xilinx', password='xilinx', timeout=10)

with SCPClient(ssh.get_transport()) as scp:
    scp.put('c:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/output_hex/program_shift256.hex', '/home/xilinx/jupyter_notebooks/output_hex/program_shift256.hex')

cmd = """echo xilinx | sudo -S env BOARD=Pynq-Z2 XILINX_XRT=/usr PYNQ_PYTHON=python3.10 /usr/local/share/pynq-venv/bin/python3 -u -c '
import sys, os
sys.path.insert(0, "/home/xilinx/jupyter_notebooks")
os.chdir("/home/xilinx/jupyter_notebooks")
from protensv_driver import ProTENSVDriver

driver = ProTENSVDriver("protensv.bit", clock_mhz=12.5)
driver.load_model("output_hex")
driver.load_program("output_hex/program_shift256.hex")

print("--- Testing Golden Inputs with Shifted Address 256 ---")
for d in range(10):
    hex_file = "output_hex/input_digit%d.hex" % d
    if os.path.exists(hex_file):
        driver.load_image_from_hex(hex_file)
        res = driver.predict()
        print("Golden %d -> Predicted: %d (Score: %d), Logits: %s" % (d, res["class"], res["winning_logit"], str(res["logits"])))
'
"""

stdin, stdout, stderr = ssh.exec_command(cmd)
print('STDOUT:')
print(stdout.read().decode())
print('STDERR:')
print(stderr.read().decode())
ssh.close()
