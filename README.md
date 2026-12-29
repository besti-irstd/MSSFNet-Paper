# MSSFNet


# 项目目录

```text
MSSFNet-Paper/
├── README.md
├── requirements.txt
├── model/
│   ├── MSSFNet.py                 # 整体网络
│   ├── loss.py                    # 损失函数
│   └── modules/
│       ├── awfe.py
│       ├── hwfp.py
│       ├── msda.py
│       ├── fcsm.py
│       ├── csa.py
│       └── basic.py               # 卷积、残差块与 Haar 小波算子
