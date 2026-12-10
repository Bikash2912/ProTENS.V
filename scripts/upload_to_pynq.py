import os, sys, paramiko
from scp import SCPClient

def upload_all():
    host = "192.168.2.99"
    user = "xilinx"
    pw   = "xilinx"
    remote_dir = "/home/xilinx/jupyter_notebooks"

    print(f"Connecting to PYNQ-Z2 at {host} ...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=pw, timeout=10)
    print("Connected successfully!")

    base_local = "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq"
    files = [
        "protensv.bit",
        "protensv.hwh",
        "protensv_driver.py",
        "protensv_mnist.ipynb"
    ]

    with SCPClient(ssh.get_transport()) as scp:
        for f in files:
            lp = os.path.join(base_local, f)
            rp = f"{remote_dir}/{f}"
            sz = os.path.getsize(lp)
            print(f"Uploading {f} ({round(sz/1024, 1)} KB) -> {rp} ...")
            scp.put(lp, rp)

        print("Uploading output_hex folder (program, weights, biases, inputs) ...")
        scp.put(os.path.join(base_local, "output_hex"), remote_dir, recursive=True)

    # Verify remote files
    stdin, stdout, stderr = ssh.exec_command(f"ls -lh {remote_dir}/protensv.bit {remote_dir}/protensv_driver.py")
    print("\nRemote deployment verification:")
    print(stdout.read().decode())
    ssh.close()
    print("✓ Full ProTENS-V deployment complete on PYNQ board!")

if __name__ == "__main__":
    upload_all()
