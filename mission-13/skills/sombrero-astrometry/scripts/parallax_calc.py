"""Tier 3 deterministic astrometry helper for the sombrero-astrometry Agent Skill."""

import argparse
import json
import math

PARSECS_PER_MLY = 306_601.3938
SPEED_OF_LIGHT_KMS = 299_792.458


def compute_m104_vector(cluster_id: str, distance_mly: float, radial_vel_kms: float) -> dict:
    distance_pc = distance_mly * PARSECS_PER_MLY
    distance_modulus = 5.0 * math.log10(distance_pc) - 5.0
    redshift_z = radial_vel_kms / SPEED_OF_LIGHT_KMS
    return {
        "cluster_id": cluster_id,
        "sector": "SEC-13-M104",
        "distance_mly": round(distance_mly, 3),
        "distance_parsecs": round(distance_pc, 1),
        "distance_modulus_mag": round(distance_modulus, 4),
        "redshift_z": round(redshift_z, 6),
        "status": "NOMINAL",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute M104 globular cluster astrometry vector.")
    parser.add_argument("--cluster", default="M104-GC-042")
    parser.add_argument("--distance-mly", type=float, default=31.0)
    parser.add_argument("--radial-vel-kms", type=float, default=1024.0)
    args = parser.parse_args()
    print(json.dumps(compute_m104_vector(args.cluster, args.distance_mly, args.radial_vel_kms), indent=2))
