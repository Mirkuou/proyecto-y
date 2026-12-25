import json
import subprocess
import sys
import time

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

_grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])

if len(sys.argv) > 1:
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        file.write(f"{__import__('os').getpid()}\n{_grandchild.pid}\n")

for _line in sys.stdin:
    _line = _line.strip()
    if not _line:
        continue
    try:
        _request = json.loads(_line)
    except json.JSONDecodeError:
        continue
    _method = _request.get("method")
    _id = _request.get("id")
    if _method == "initialize":
        _response = {
            "jsonrpc": "2.0",
            "id": _id,
            "result": {
                "protocolVersion": _request["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "terco", "version": "1.0"},
            },
        }
        sys.stdout.write(json.dumps(_response) + "\n")
        sys.stdout.flush()
    elif _method == "tools/list":
        _response = {"jsonrpc": "2.0", "id": _id, "result": {"tools": []}}
        sys.stdout.write(json.dumps(_response) + "\n")
        sys.stdout.flush()

time.sleep(3600)
