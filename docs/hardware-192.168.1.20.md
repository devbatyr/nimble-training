# Hardware snapshot: 192.168.1.20 (anatolyi)

Captured: 2026-10-19 12:15 UTC

## GPU (nvidia-smi)
```
Mon Oct 19 12:15:55 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.99.02              Driver Version: 595.99.02      CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3060        Off |   00000000:2B:00.0 Off |                  N/A |
|  0%   34C    P8              9W /  170W |       1MiB /  12288MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

Driver: 595.99.02
CUDA (driver-supported): 13.2

## CPU (lscpu | head)
```
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           48 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  12
On-line CPU(s) list:                     0-11
Vendor ID:                               AuthenticAMD
Model name:                              AMD Ryzen 5 5600 6-Core Processor
CPU family:                              25
Model:                                   33
```

## Memory (free -h)
```
               total        used        free      shared  buff/cache   available
Mem:            30Gi       1.4Gi        26Gi       1.5Mi       2.4Gi        28Gi
Swap:          8.0Gi          0B       8.0Gi
```

## Disk (df -h ~ /usr/share/ollama)
```
Filesystem                         Size  Used Avail Use% Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv  936G   53G  845G   6% /
/dev/mapper/ubuntu--vg-ubuntu--lv  936G   53G  845G   6% /
```

## Ollama

Version: `{"version":"0.40.4"}`

```
NAME                              ID              SIZE      MODIFIED    
nimble-v3:9b                      6f0e87f39800    9.5 GB    4 days ago     
qwen3:14b                         bdbd181c33f2    9.3 GB    8 days ago     
gemma4:12b                        6114515d63c1    8.0 GB    8 days ago     
paraphrase-multilingual:latest    ba13c2e06707    562 MB    4 weeks ago    
bge-m3:latest                     790764642607    1.2 GB    4 weeks ago    
nomic-embed-text:latest           0a109f422b47    274 MB    4 weeks ago    
llama3.1:8b                       46e0c10c039e    4.9 GB    6 weeks ago    
```
