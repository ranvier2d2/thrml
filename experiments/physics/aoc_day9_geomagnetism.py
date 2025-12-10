"""
AoC Day 9 Geomagnetic Physics Visualization

This module reinterprets the Advent of Code Day 9 "Movie Theater" rectangle problem
through the lens of geomagnetic dipole physics and Laplace transform analysis.

Physics Mapping:
| AoC Concept     | Physics Analog                          |
|-----------------|----------------------------------------|
| Red tiles       | Magnetic poles (North/South)           |
| Rectangle area  | Magnetic flux Phi = integral B dot dA  |
| Coordinates     | Equirectangular projection             |
| Width/Height    | Laplace time constants tau_1, tau_2    |

This is NOT the primary AoC solver - it's an educational/physics visualization
that uses the AoC maximum-area answer as a parameter for geomagnetic mapping.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Point:
    """A red tile coordinate in the AoC grid."""

    x: int
    y: int


def parse_puzzle_input(input_text: str) -> list[Point]:
    """Parse AoC Day 9 puzzle input into Point objects."""
    points = []
    for line in input_text.strip().split("\n"):
        if "," in line:
            x, y = map(int, line.strip().split(","))
            points.append(Point(x, y))
    return points


def max_rectangle(points: list[Point]) -> tuple[int, tuple[Point, Point] | None]:
    """
    O(n^2) brute force to find maximum rectangle area.

    For any two red tiles as opposite corners, the rectangle area is:
    area = (|x1 - x2| + 1) * (|y1 - y2| + 1)

    Returns:
        Tuple of (best_area, (corner1, corner2))
    """
    best_area = 0
    best_pair: tuple[Point, Point] | None = None

    for i, p1 in enumerate(points):
        for p2 in points[i + 1 :]:
            width = abs(p1.x - p2.x) + 1
            height = abs(p1.y - p2.y) + 1
            area = width * height
            if area > best_area:
                best_area = area
                best_pair = (p1, p2)

    return best_area, best_pair


def campo_dipolar(lon: np.ndarray, lat: np.ndarray, m: float = 8.0e22, R: float = 6.371e6) -> np.ndarray:
    """
    Calculate dipolar magnetic field magnitude at Earth's surface.

    The geomagnetic field approximation uses the dipole formula:
    B = (mu_0 / 4pi) * (m / R^3) * sqrt(1 + 3*sin^2(lat))

    Args:
        lon: Longitude array (degrees) - not used in dipole model but kept for API
        lat: Latitude array (degrees)
        m: Magnetic dipole moment (A*m^2), default ~8e22 for Earth
        R: Earth radius (m), default 6.371e6

    Returns:
        Magnetic field magnitude in microteslas
    """
    mu_0 = 4 * np.pi * 1e-7  # Permeability of free space
    lat_rad = np.radians(lat)

    # Dipole field magnitude formula
    B = (mu_0 / (4 * np.pi)) * (m / R**3) * np.sqrt(1 + 3 * np.sin(lat_rad) ** 2)

    return B * 1e6  # Convert to microteslas


def flujo_magnetico_rectangular(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
    B_grid: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    R: float = 6.371e6,
) -> float:
    """
    Calculate magnetic flux through a rectangular region.

    This is the physics analog to the AoC rectangle area:
    Phi = integral integral B dot dA

    Args:
        lon1, lat1: First corner coordinates (degrees)
        lon2, lat2: Second corner coordinates (degrees)
        B_grid: 2D array of magnetic field values
        lons: Longitude array
        lats: Latitude array
        R: Earth radius (m)

    Returns:
        Magnetic flux in Weber (Wb)
    """
    # Create masks for the rectangular region
    lon_mask = (lons >= min(lon1, lon2)) & (lons <= max(lon1, lon2))
    lat_mask = (lats >= min(lat1, lat2)) & (lats <= max(lat1, lat2))

    # Extract field values in rectangle
    B_rect = B_grid[np.ix_(lat_mask, lon_mask)]

    # Grid spacing in radians
    delta_lon = np.radians(lons[1] - lons[0])
    delta_lat = np.radians(lats[1] - lats[0])

    # Integrate: sum B * dA where dA = R^2 * cos(lat) * d_lon * d_lat
    flujo = 0.0
    lats_in_rect = lats[lat_mask]
    for i, lat in enumerate(lats_in_rect):
        dA = R**2 * np.cos(np.radians(lat)) * delta_lon * delta_lat
        flujo += np.sum(B_rect[i, :]) * dA

    return flujo


def respuesta_geomagnetica(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    """
    Inverse Laplace transform of second-order geomagnetic response.

    Transfer function: H(s) = K / [(s + 1/tau1)(s + 1/tau2)]

    The time-domain response h(t) represents how geomagnetic disturbances
    decay with two characteristic time constants derived from the AoC
    rectangle dimensions.

    Args:
        t: Time array (seconds)
        tau1: First time constant (from rectangle width)
        tau2: Second time constant (from rectangle height)

    Returns:
        Impulse response h(t)
    """
    K = 1.0  # Gain factor

    # Handle degenerate case of equal time constants
    if abs(tau1 - tau2) < 1e-10:
        return K * t * np.exp(-t / tau1) / tau1**2

    # Partial fraction expansion result
    coef = K * tau1 * tau2 / (tau1 - tau2)
    return coef * (np.exp(-t / tau1) - np.exp(-t / tau2))


def compute_sha256(filepath: str) -> str:
    """Compute SHA256 checksum of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def create_geomagnetic_field_plot(
    lons: np.ndarray,
    lats: np.ndarray,
    B_field: np.ndarray,
    best_pair: tuple[Point, Point],
    coord_scale: tuple[float, float],
    output_path: str,
) -> str:
    """
    Create visualization of dipolar magnetic field with AoC rectangle overlay.

    Args:
        lons, lats: Coordinate arrays
        B_field: 2D magnetic field array
        best_pair: The two corner points of the maximum rectangle
        coord_scale: (lon_scale, lat_scale) to map AoC coords to geo coords
        output_path: Path to save the figure

    Returns:
        SHA256 checksum of saved file
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot magnetic field
    LON, LAT = np.meshgrid(lons, lats)
    contour = ax.contourf(LON, LAT, B_field, levels=50, cmap="RdYlBu_r")
    plt.colorbar(contour, ax=ax, label="|B| (microtesla)")

    # Map AoC coordinates to geographic coordinates
    p1, p2 = best_pair
    lon1 = (p1.x * coord_scale[0]) - 180
    lon2 = (p2.x * coord_scale[0]) - 180
    lat1 = (p1.y * coord_scale[1]) - 90
    lat2 = (p2.y * coord_scale[1]) - 90

    # Draw rectangle
    rect_lons = [lon1, lon2, lon2, lon1, lon1]
    rect_lats = [lat1, lat1, lat2, lat2, lat1]
    ax.plot(rect_lons, rect_lats, "k-", linewidth=2, label="AoC Max Rectangle")
    ax.scatter([lon1, lon2], [lat1, lat2], c="red", s=100, zorder=5, marker="*", label="Red Tiles (Poles)")

    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.set_title(
        "Geomagnetic Dipole Field with AoC Day 9 Rectangle Mapping\n"
        r"$\Phi = \iint \mathbf{B} \cdot d\mathbf{A}$ (Flux analog to Area)"
    )
    ax.legend(loc="lower left")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return compute_sha256(output_path)


def create_s_plane_plot(tau1: float, tau2: float, output_path: str) -> str:
    """
    Create s-plane pole-zero plot for the geomagnetic transfer function.

    H(s) = K / [(s + 1/tau1)(s + 1/tau2)]

    Poles are at s = -1/tau1 and s = -1/tau2

    Args:
        tau1, tau2: Time constants from AoC rectangle dimensions
        output_path: Path to save the figure

    Returns:
        SHA256 checksum of saved file
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Calculate pole locations
    pole1 = -1 / tau1
    pole2 = -1 / tau2

    # Plot poles
    ax.scatter(
        [pole1, pole2], [0, 0], marker="x", s=200, c="red", linewidths=3, label=f"Poles: s = {pole1:.2e}, {pole2:.2e}"
    )

    # Draw axes
    ax.axhline(y=0, color="k", linewidth=0.5)
    ax.axvline(x=0, color="k", linewidth=0.5)

    # Shade stable region (left half-plane)
    ax.axvspan(ax.get_xlim()[0], 0, alpha=0.1, color="green", label="Stable Region")

    # Add unit circle for reference
    theta = np.linspace(0, 2 * np.pi, 100)
    scale = max(abs(pole1), abs(pole2)) * 0.5
    ax.plot(scale * np.cos(theta), scale * np.sin(theta), "b--", alpha=0.3, label="Reference Circle")

    ax.set_xlabel(r"Re(s) [$s^{-1}$]")
    ax.set_ylabel(r"Im(s) [$s^{-1}$]")
    ax.set_title("Laplace s-Plane: Geomagnetic Response Poles\n" r"$H(s) = \frac{K}{(s + 1/\tau_1)(s + 1/\tau_2)}$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Add annotations
    ax.annotate(
        f"tau_1 = {tau1:.1f}s\n(from width)",
        xy=(pole1, 0),
        xytext=(pole1, scale * 0.5),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
        ha="center",
    )
    ax.annotate(
        f"tau_2 = {tau2:.1f}s\n(from height)",
        xy=(pole2, 0),
        xytext=(pole2, -scale * 0.5),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
        ha="center",
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return compute_sha256(output_path)


def create_temporal_response_plot(tau1: float, tau2: float, best_area: int, output_path: str) -> str:
    """
    Create temporal response plot h(t) from inverse Laplace transform.

    Args:
        tau1, tau2: Time constants from AoC rectangle dimensions
        best_area: The AoC answer (maximum rectangle area)
        output_path: Path to save the figure

    Returns:
        SHA256 checksum of saved file
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Time array - extend to see full decay
    t_max = max(tau1, tau2) * 5
    t = np.linspace(0, t_max, 1000)

    # Compute impulse response
    h_t = respuesta_geomagnetica(t, tau1, tau2)

    # Plot impulse response
    ax1.plot(t, h_t, "b-", linewidth=2, label="h(t) - Impulse Response")
    ax1.axhline(y=0, color="k", linewidth=0.5)

    # Mark time constants
    ax1.axvline(x=tau1, color="r", linestyle="--", alpha=0.7, label=f"tau_1 = {tau1:.1f}s (width)")
    ax1.axvline(x=tau2, color="g", linestyle="--", alpha=0.7, label=f"tau_2 = {tau2:.1f}s (height)")

    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("h(t)")
    ax1.set_title(
        "Geomagnetic Impulse Response (Inverse Laplace Transform)\n"
        f"AoC Area = {best_area} -> Time Constants from Rectangle Dimensions"
    )
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Step response (integral of impulse response)
    # For H(s) = K/[(s+a)(s+b)], step response is H(s)/s
    step_response = np.cumsum(h_t) * (t[1] - t[0])

    ax2.plot(t, step_response, "r-", linewidth=2, label="Step Response")
    ax2.axhline(
        y=tau1 * tau2, color="k", linestyle=":", alpha=0.7, label=f"Steady State = tau_1 * tau_2 = {tau1*tau2:.1f}"
    )

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Step Response")
    ax2.set_title("Geomagnetic Step Response (Cumulative Flux)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return compute_sha256(output_path)


# AoC Day 9 Puzzle Input
PUZZLE_INPUT = """97819,50153
97819,51361
97695,51361
97695,52560
97478,52560
97478,53816
98081,53816
98081,54975
97418,54975
97418,56200
97473,56200
97473,57459
97673,57459
97673,58694
97628,58694
97628,59810
96976,59810
96976,60944
96485,60944
96485,62061
95974,62061
95974,63248
95748,63248
95748,64662
96214,64662
96214,65764
95642,65764
95642,66755
94801,66755
94801,67896
94390,67896
94390,69110
94141,69110
94141,70168
93526,70168
93526,71446
93369,71446
93369,72267
92298,72267
92298,73226
91531,73226
91531,74355
91073,74355
91073,75528
90666,75528
90666,76633
90131,76633
90131,77691
89515,77691
89515,78771
88919,78771
88919,79538
87908,79538
87908,80478
87135,80478
87135,81550
86514,81550
86514,81966
85154,81966
85154,83369
84879,83369
84879,84065
83848,84065
83848,84550
82633,84550
82633,85553
81914,85553
81914,86608
81224,86608
81224,87400
80297,87400
80297,87882
79129,87882
79129,89069
78496,89069
78496,89747
77476,89747
77476,89792
76042,89792
76042,90412
75009,90412
75009,91317
74144,91317
74144,91746
72996,91746
72996,92544
72050,92544
72050,93038
70940,93038
70940,93570
69850,93570
69850,93848
68650,93848
68650,94995
67806,94995
67806,95319
66619,95319
66619,95177
65280,95177
65280,95556
64133,95556
64133,96445
63128,96445
63128,96494
61879,96494
61879,96939
60734,96939
60734,97073
59516,97073
59516,97437
58345,97437
58345,97884
57178,97884
57178,97310
55871,97310
55871,97628
54689,97628
54689,97534
53466,97534
53466,97639
52263,97639
52263,98179
51066,98179
51066,98009
49846,98009
49846,97587
48641,97587
48641,97442
47441,97442
47441,97554
46225,97554
46225,97865
44977,97865
44977,97399
43808,97399
43808,97907
42503,97907
42503,96814
41454,96814
41454,97405
40099,97405
40099,96388
39078,96388
39078,96382
37832,96382
37832,96415
36557,96415
36557,95283
35632,95283
35632,95832
34169,95832
34169,94609
33315,94609
33315,94140
32203,94140
32203,93620
31115,93620
31115,93612
29791,93612
29791,92816
28827,92816
28827,92854
27439,92854
27439,92120
26444,92120
26444,91350
25479,91350
25479,91029
24243,91029
24243,90150
23354,90150
23354,88965
22693,88965
22693,88616
21452,88616
21452,87622
20684,87622
20684,87088
19560,87088
19560,86108
18800,86108
18800,85166
18022,85166
18022,84526
16968,84526
16968,83798
15983,83798
15983,83275
14768,83275
14768,82119
14219,82119
14219,81229
13385,81229
13385,80353
12529,80353
12529,78959
12338,78959
12338,78258
11257,78258
11257,77432
10316,77432
10316,76306
9804,76306
9804,75257
9186,75257
9186,74070
8808,74070
8808,73346
7617,73346
7617,72112
7336,72112
7336,71130
6571,71130
6571,69839
6453,69839
6453,68884
5601,68884
5601,67730
5195,67730
5195,66371
5358,66371
5358,65433
4369,65433
4369,64085
4595,64085
4595,62951
4183,62951
4183,61942
3257,61942
3257,60761
2939,60761
2939,59474
3133,59474
3133,58235
3186,58235
3186,57057
2924,57057
2924,55964
1943,55964
1943,54727
1983,54727
1983,53526
1643,53526
1643,52258
2454,52258
2454,51063
1936,51063
1936,50143
94800,50143
94800,48628
1967,48628
1967,47420
2174,47420
2174,46235
2572,46235
2572,45009
2439,45009
2439,43789
2455,43789
2455,42617
2817,42617
2817,41320
2452,41320
2452,40171
2941,40171
2941,39071
3579,39071
3579,37926
3978,37926
3978,36593
3706,36593
3706,35458
4168,35458
4168,34184
4208,34184
4208,33283
5303,33283
5303,32050
5479,32050
5479,31124
6400,31124
6400,29843
6498,29843
6498,28596
6717,28596
6717,27511
7282,27511
7282,26340
7694,26340
7694,25288
8327,25288
8327,24719
9728,24719
9728,23535
10122,23535
10122,22481
10731,22481
10731,21219
11068,21219
11068,20260
11832,20260
11832,19402
12719,19402
12719,18681
13753,18681
13753,17399
14147,17399
14147,16842
15341,16842
15341,15813
16031,15813
16031,15227
17157,15227
17157,14012
17695,14012
17695,13399
18782,13399
18782,12438
19572,12438
19572,12015
20791,12015
20791,11392
21840,11392
21840,10247
22519,10247
22519,10010
23828,10010
23828,9084
24678,9084
24678,8491
25744,8491
25744,7863
26788,7863
26788,6987
27707,6987
27707,6573
28870,6573
28870,5960
29935,5960
29935,5408
31033,5408
31033,4964
32177,4964
32177,4548
33332,4548
33332,4435
34588,4435
34588,4188
35787,4188
35787,4063
37014,4063
37014,3490
38116,3490
38116,3175
39292,3175
39292,3040
40506,3040
40506,2347
41616,2347
41616,2950
42946,2950
42946,2088
44053,2088
44053,2542
45327,2542
45327,2293
46520,2293
46520,2372
47737,2372
47737,1604
48928,1604
48928,1823
50154,1823
50154,2178
51365,2178
51365,1738
52602,1738
52602,1788
53826,1788
53826,2273
55007,2273
55007,2068
56260,2068
56260,2614
57414,2614
57414,3231
58537,3231
58537,2920
59832,2920
59832,3681
60904,3681
60904,3946
62081,3946
62081,4131
63283,4131
63283,4652
64387,4652
64387,4844
65596,4844
65596,5340
66703,5340
66703,5487
67945,5487
67945,5728
69166,5728
69166,6794
70019,6794
70019,7116
71206,7116
71206,7226
72517,7226
72517,7707
73651,7707
73651,8446
74640,8446
74640,9118
75664,9118
75664,10000
76545,10000
76545,10362
77777,10362
77777,11195
78686,11195
78686,12344
79340,12344
79340,12818
80515,12818
80515,13383
81638,13383
81638,14591
82196,14591
82196,14977
83505,14977
83505,16181
84036,16181
84036,16826
85122,16826
85122,17980
85670,17980
85670,19070
86263,19070
86263,19578
87553,19578
87553,20767
88016,20767
88016,21839
88608,21839
88608,22815
89324,22815
89324,23773
90072,23773
90072,24865
90613,24865
90613,25784
91439,25784
91439,26819
92080,26819
92080,27995
92456,27995
92456,28855
93456,28855
93456,30075
93733,30075
93733,31143
94332,31143
94332,32193
94995,32193
94995,33560
94829,33560
94829,34660
95352,34660
95352,35816
95717,35816
95717,36836
96569,36836
96569,38156
96354,38156
96354,39394
96376,39394
96376,40441
97281,40441
97281,41617
97650,41617
97650,42900
97353,42900
97353,44047
97963,44047
97963,45312
97609,45312
97609,46476
98312,46476
98312,47743
97494,47743
97494,48929
98347,48929
98347,50153"""


def main():
    """Main entry point for the geomagnetic physics visualization."""
    print("=" * 60)
    print("AoC Day 9 Geomagnetic Physics Visualization")
    print("=" * 60)

    # 1. Parse puzzle input and compute AoC answer
    print("\n[DATA] Parsing AoC Day 9 puzzle input...")
    points = parse_puzzle_input(PUZZLE_INPUT)
    print(f"  Loaded {len(points)} red tile coordinates")

    print("\n[INFO] Computing maximum rectangle area...")
    best_area, best_pair = max_rectangle(points)

    if best_pair is None:
        print("ERROR: Could not find valid rectangle")
        return

    p1, p2 = best_pair
    width = abs(p1.x - p2.x) + 1
    height = abs(p1.y - p2.y) + 1

    print(f"\n  AoC Answer: {best_area}")
    print(f"  Corner 1: ({p1.x}, {p1.y})")
    print(f"  Corner 2: ({p2.x}, {p2.y})")
    print(f"  Width: {width}, Height: {height}")

    # 2. Derive physics parameters from AoC solution
    print("\n[KNOWLEDGE] Mapping AoC solution to physics parameters...")

    # Time constants scaled from rectangle dimensions
    # Using factor of 10 to get reasonable time scales
    tau1 = width * 10  # seconds
    tau2 = height * 10  # seconds

    print(f"  tau_1 (from width): {tau1:.1f} s")
    print(f"  tau_2 (from height): {tau2:.1f} s")

    # Coordinate scaling for geographic mapping
    # Map AoC coordinates to [-180, 180] x [-90, 90]
    max_x = max(p.x for p in points)
    max_y = max(p.y for p in points)
    lon_scale = 360 / max_x
    lat_scale = 180 / max_y

    print(f"  Coordinate scale: lon={lon_scale:.6f}, lat={lat_scale:.6f}")

    # 3. Generate geomagnetic field grid
    print("\n[ACTION] Generating geomagnetic dipole field...")
    lons = np.linspace(-180, 180, 361)
    lats = np.linspace(-90, 90, 181)
    LON, LAT = np.meshgrid(lons, lats)
    B_field = campo_dipolar(LON, LAT)

    print(f"  Field range: {B_field.min():.2f} - {B_field.max():.2f} microtesla")

    # 4. Calculate magnetic flux through AoC rectangle
    lon1 = (p1.x * lon_scale) - 180
    lon2 = (p2.x * lon_scale) - 180
    lat1 = (p1.y * lat_scale) - 90
    lat2 = (p2.y * lat_scale) - 90

    flujo = flujo_magnetico_rectangular(lon1, lat1, lon2, lat2, B_field, lons, lats)
    print(f"\n  Magnetic flux through rectangle: {flujo:.2e} Wb")
    print(f"  (Physics analog to AoC area = {best_area})")

    # 5. Create visualizations
    output_dir = Path("/home/ubuntu/screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[ACTION] Generating visualizations...")

    # Plot 1: Geomagnetic field with rectangle
    path1 = str(output_dir / "aoc_day9_geomag_field.png")
    sha1 = create_geomagnetic_field_plot(lons, lats, B_field, best_pair, (lon_scale, lat_scale), path1)
    print(f"  Saved: {path1}")
    print(f"  SHA256: {sha1}")

    # Plot 2: S-plane poles
    path2 = str(output_dir / "aoc_day9_s_plane_poles.png")
    sha2 = create_s_plane_plot(tau1, tau2, path2)
    print(f"  Saved: {path2}")
    print(f"  SHA256: {sha2}")

    # Plot 3: Temporal response
    path3 = str(output_dir / "aoc_day9_geomag_response.png")
    sha3 = create_temporal_response_plot(tau1, tau2, best_area, path3)
    print(f"  Saved: {path3}")
    print(f"  SHA256: {sha3}")

    # 6. Summary
    print("\n" + "=" * 60)
    print("[WISDOM] Summary")
    print("=" * 60)
    print(
        f"""
Physics Mapping Complete:
  - AoC Maximum Rectangle Area: {best_area}
  - Magnetic Flux (Phi): {flujo:.2e} Wb
  - Time Constants: tau_1={tau1:.1f}s, tau_2={tau2:.1f}s
  - Transfer Function: H(s) = K/[(s + {1/tau1:.2e})(s + {1/tau2:.2e})]

Visualizations saved to /home/ubuntu/screenshots/:
  1. aoc_day9_geomag_field.png - Dipolar field with AoC rectangle
  2. aoc_day9_s_plane_poles.png - Laplace s-plane poles
  3. aoc_day9_geomag_response.png - Temporal response h(t)

Open Browser tab -> Dolphin -> /home/ubuntu/screenshots/ to view visualizations.
"""
    )

    return best_area, flujo, (tau1, tau2)


if __name__ == "__main__":
    main()
