# 🚦 Adaptive Traffic Signal Optimization Using Computer Vision and Deep Reinforcement Learning

<img width="1376" height="1055" alt="Screenshot 2026-12-01 111838" src="https://github.com/user-attachments/assets/11b42d7e-5fa0-4e4d-a47b-59e60614c727" />
<img width="1471" height="1065" alt="Screenshot 2026-12-01 111823" src="https://github.com/user-attachments/assets/cf8f6dfa-b45e-4768-8f09-1bb0c4cec491" />
<img width="1472" height="910" alt="Screenshot 2026-12-01 111719" src="https://github.com/user-attachments/assets/75ef4c64-0d0e-4437-8e32-e3e31c7f8164" />
<img width="1333" height="688" alt="Screenshot 2026-12-01 100731" src="https://github.com/user-attachments/assets/f2b8d5d6-9b37-49d2-aa9d-9f6179c233d1" />
<img width="1417" height="937" alt="Screenshot 2026-12-01 111609" src="https://github.com/user-attachments/assets/0f1809ed-90b6-467d-bc66-70e21e15b857" />
<img width="1413" height="1048" alt="Screenshot 2026-12-01 111631" src="https://github.com/user-attachments/assets/2cdbc481-7530-47f2-8768-3c39f367df8f" />
<img width="1407" height="1012" alt="Screenshot 2026-12-01 111704" src="https://github.com/user-attachments/assets/f96f4d81-ca93-4490-91b7-d1abe3f65b46" />
<img width="1437" height="997" alt="Screenshot 2026-12-01 111732" src="https://github.com/user-attachments/assets/880ebd29-adf7-4a42-830b-1479d80d683c" />
<img width="1467" height="1017" alt="Screenshot 2026-12-01 111849" src="https://github.com/user-attachments/assets/9f101ebb-0bd5-47e6-bf8f-f99c98447b67" />


An intelligent traffic management system that uses **YOLO-based Computer Vision** and **Deep Q-Network (DQN)** to analyze traffic conditions and optimize traffic signal decisions at a four-way intersection.

The project aims to reduce vehicle waiting time and traffic congestion while improving traffic flow and intersection throughput.

## 📌 Project Overview

Traditional traffic signals generally operate using fixed timings, regardless of the actual traffic conditions on the roads.

Our proposed system uses computer vision to detect vehicles and estimate traffic conditions. A Deep Q-Network (DQN) uses this information to select suitable traffic signal programs dynamically.

The system is designed around a four-way intersection with four approaches:

- North
- South
- East
- West

The traffic simulation is performed using **SUMO**, while Python communicates with the simulator through **TraCI**.

## 🎯 Objectives

- Detect and classify vehicles using computer vision.
- Identify traffic density on all four approaches.
- Estimate vehicle queue length and waiting time.
- Apply Deep Reinforcement Learning for adaptive traffic signal control.
- Reduce unnecessary vehicle waiting time and traffic congestion.
- Provide emergency vehicle priority for ambulances as an extension.
- Compare adaptive traffic control with conventional fixed-time control.

## 🏗️ System Architecture

```text
             Traffic Images / Video
                      |
                      v
             Computer Vision (YOLO)
                      |
                      v
             Vehicle Detection
                      |
                      v
          Traffic Information Extraction
        (Density, Queue Length, Waiting Time)
                      |
                      v
               DQN Agent
                      |
                      v
          Traffic Signal Action Selection
                      |
                      v
               TraCI Interface
                      |
                      v
                SUMO Simulator
                      |
                      v
             New Traffic Conditions
                      |
                      +-----------> DQN Agent
                      |
                      v
              Performance Metrics
                      |
                      v
              Streamlit Dashboard
```

## 🧠 Deep Q-Network (DQN)

The project uses Deep Q-Learning to select traffic signal programs based on the current traffic state.

### 1. State Representation

The proposed DQN state contains **17 input features**.

| State information | Dimensions |
|---|---:|
| Vehicle density for 4 approaches | 4 |
| Queue length for 4 approaches | 4 |
| Waiting time for 4 approaches | 4 |
| Active signal phase (one-hot encoding) | 4 |
| Elapsed green time | 1 |
| **Total** | **17** |

Therefore:

`State Dimension = 12 + 4 + 1 = 17`

### 2. Action Space

The DQN selects from the predefined traffic signal programs supported by the controller.

### 3. Reward Function

The reward is designed to penalize unnecessary vehicle waiting time and encourage smoother traffic movement.

A possible waiting-time-based reward formulation is:

\[
R_t=-\sum_{i=1}^{4}W_i(t)
\]

Where:

- \(R_t\) = reward at time step \(t\)
- \(W_i(t)\) = waiting time on approach \(i\)

The exact reward formulation depends on the implemented controller.

### 4. DQN Training

The DQN uses the following concepts:

- Experience Replay
- Epsilon-Greedy Exploration
- Target Network
- Bellman Equation
- Neural Network Optimization using Adam

The agent learns by interacting with the SUMO simulation and receiving rewards based on traffic conditions.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Computer Vision | YOLO |
| Deep Learning | PyTorch |
| Reinforcement Learning | Deep Q-Network (DQN) |
| Traffic Simulation | SUMO |
| Simulator Communication | TraCI |
| Dashboard | Streamlit |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly, Matplotlib |
| Development Environment | Visual Studio Code |

## 📊 Performance Evaluation

The proposed adaptive traffic control system is evaluated against a fixed-time traffic signal controller.

The following metrics are considered:

| Metric | Purpose |
|---|---|
| Average Waiting Time | Measures vehicle delay |
| Average Queue Length | Measures traffic congestion |
| Maximum Queue Length | Identifies peak congestion |
| Throughput | Measures completed vehicles per hour |
| Average Travel Time | Measures journey duration |
| Time Loss | Measures additional travel time caused by traffic |

### Throughput Calculation

\[
Throughput =
\frac{Vehicles\ Arrived}{Simulation\ Duration}
\times 3600
\]

The objective is to reduce waiting time and queue length while improving throughput.

## 📁 Project Structure

The project is organized into modules for detection, simulation, reinforcement learning, and dashboard visualization.

```text
Adaptive-Traffic-Optimization/
│
├── app/
│   └── dashboard.py
│
├── sumo/
│   └── network/
│       └── four_way.net.xml
│
├── models/
│   └── dqn_via_ai.pt
│
├── data/
│
├── results/
│   ├── charts/
│   ├── detected.jpg
│   └── simulation_metrics.csv
│
├── scripts/
│   ├── run_detection.py
│   └── run_baseline.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust this structure to match the actual files and folders in your GitHub repository.*

## ⚙️ Installation and Setup

### Prerequisites

- Windows 10/11
- Python 3.11
- Visual Studio Code
- Eclipse SUMO
- Git

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

```bash
cd Adaptive-Traffic-Optimization
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### Step 4: Verify SUMO Installation

```bash
sumo --version
```

Ensure SUMO is installed and its executable path is configured correctly.

### Step 5: Run the Dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard should open in your browser.

## 🚀 Expected Outcomes

- Intelligent traffic monitoring using computer vision.
- Traffic-aware signal decisions using reinforcement learning.
- Reduced average waiting time.
- Reduced vehicle queue length.
- Improved intersection throughput.
- Performance comparison between fixed-time and adaptive traffic control.

## 🔮 Future Scope

- Reliable ambulance detection and emergency signal priority.
- Real-time CCTV camera integration.
- Vehicle tracking and unique vehicle counting.
- Multi-intersection traffic signal coordination.
- Multi-agent reinforcement learning.
- Deployment in real-world traffic environments.

## 👨‍💻 Project Information

**Project Title:** Adaptive Traffic Signal Optimization Using Computer Vision and Deep Reinforcement Learning

**Domain:** Artificial Intelligence, Computer Vision, Deep Reinforcement Learning, Intelligent Transportation Systems

**Platform:** Python, SUMO and Streamlit

## 📄 References

- SUMO – Simulation of Urban MObility: https://sumo.dlr.de/
- Ultralytics YOLO Documentation: https://docs.ultralytics.com/
- PyTorch Documentation: https://pytorch.org/docs/
- Streamlit Documentation: https://docs.streamlit.io/

---

⭐ If you find this project interesting, consider giving the repository a star!
