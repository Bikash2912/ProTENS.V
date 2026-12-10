import paramiko
from scp import SCPClient

def update_driver_and_nb():
    host = "192.168.2.99"
    user = "xilinx"
    pw   = "xilinx"
    remote_dir = "/home/xilinx/jupyter_notebooks"

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=pw, timeout=10)

    with SCPClient(ssh.get_transport()) as scp:
        scp.put("C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv_driver.py", f"{remote_dir}/protensv_driver.py")
        scp.put("C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq/protensv_mnist.ipynb", f"{remote_dir}/protensv_mnist.ipynb")

    ssh.close()
    print("Updated driver and notebook deployed!")

if __name__ == "__main__":
    update_driver_and_nb()
