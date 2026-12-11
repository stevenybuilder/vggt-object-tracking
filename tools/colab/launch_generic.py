import subprocess, shutil, os, sys
NAME = open("/content/_launch_name.txt").read().strip()
shutil.copy(f"/content/{NAME}.py", f"/content/vggt_run/_drivers/{NAME}.py")
cmd = (f"cd /content/vggt_run && setsid nohup python3 /content/vggt_run/_drivers/{NAME}.py > "
       f"/content/vggt_run/_logs/{NAME}.log 2>&1 < /dev/null & echo launched {NAME}")
print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout)
