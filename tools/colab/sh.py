"""Run a shell command on the runtime under the lock and print its output.  python3 sh.py '<shell cmd>'"""
import subprocess, sys
S = "gpu-l4-s-ass1a0-2cq475dcn45k4"
code = "import subprocess;r=subprocess.run(%r,shell=True,capture_output=True,text=True);print(r.stdout+r.stderr)" % sys.argv[1]
subprocess.run([sys.executable, "/Users/stevenyang/Documents/vggt/tools/colab/rexec.py", S, "-c", code])
