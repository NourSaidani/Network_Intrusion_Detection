
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
np.random.seed(42)

N_NORMAL = 3000
N_INTRUSION = 2000


def generate_normal_traffic(n):
    """Generate simulated legitimate network traffic."""

    return pd.DataFrame({
        "duration": np.random.exponential(5, n),
        "src_bytes": np.random.lognormal(7, 1, n),
        "dst_bytes": np.random.lognormal(8, 1, n),
        "packet_count": np.random.poisson(25, n) + 1,
        "failed_connections": np.random.poisson(0.2, n),
        "unique_ports": np.random.randint(1, 4, n),
        "protocol": np.random.choice(["TCP", "UDP", "ICMP"], n,
                                     p=[0.65, 0.30, 0.05]),
        "connection_rate": np.random.gamma(2, 1, n),
        "label": "Normal"
    })


def generate_intrusion_traffic(n):
    """Generate several types of simulated intrusion traffic."""

    traffic = []

    for i in range(n):
        attack = np.random.choice(
            ["Port_Scan", "Brute_Force", "DoS"],
            p=[0.35, 0.35, 0.30]
        )

        if attack == "Port_Scan":
            row = {
                "duration": np.random.uniform(0.01, 1),
                "src_bytes": np.random.randint(20, 300),
                "dst_bytes": np.random.randint(0, 100),
                "packet_count": np.random.randint(5, 40),
                "failed_connections": np.random.randint(10, 50),
                "unique_ports": np.random.randint(15, 100),
                "protocol": "TCP",
                "connection_rate": np.random.uniform(20, 100)
            }

        elif attack == "Brute_Force":
            row = {
                "duration": np.random.uniform(1, 10),
                "src_bytes": np.random.randint(100, 1000),
                "dst_bytes": np.random.randint(50, 500),
                "packet_count": np.random.randint(10, 80),
                "failed_connections": np.random.randint(5, 30),
                "unique_ports": np.random.randint(1, 3),
                "protocol": "TCP",
                "connection_rate": np.random.uniform(5, 30)
            }

        else:  # DoS
            row = {
                "duration": np.random.uniform(0.01, 2),
                "src_bytes": np.random.randint(10000, 100000),
                "dst_bytes": np.random.randint(0, 1000),
                "packet_count": np.random.randint(500, 5000),
                "failed_connections": np.random.randint(0, 10),
                "unique_ports": np.random.randint(1, 5),
                "protocol": np.random.choice(["TCP", "UDP", "ICMP"]),
                "connection_rate": np.random.uniform(100, 1000)
            }

        row["label"] = "Intrusion"
        traffic.append(row)

    return pd.DataFrame(traffic)


def main():
    normal = generate_normal_traffic(N_NORMAL)
    intrusion = generate_intrusion_traffic(N_INTRUSION)

    dataset = pd.concat([normal, intrusion], ignore_index=True)

    # Shuffle the dataset
    dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save dataset
    output_path = Path(__file__).resolve().parent.parent / "data"
    output_path.mkdir(exist_ok=True)

    file_path = output_path / "network_traffic.csv"
    dataset.to_csv(file_path, index=False)

    print("NETWORK TRAFFIC DATASET GENERATED")
    print("---------------------------------")
    print(f"Total records: {len(dataset)}")
    print(f"Features: {len(dataset.columns) - 1}")
    print("\nClass distribution:")
    print(dataset["label"].value_counts())
    print(f"\nSaved to: {file_path}")


if __name__ == "__main__":
    main()
