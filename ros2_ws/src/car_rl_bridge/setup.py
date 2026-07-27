from glob import glob

from setuptools import find_packages, setup


package_name = "car_rl_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="robot",
    maintainer_email="robot@example.com",
    description="ROS 2 bridge for a trained differential-drive RL policy.",
    license="Apache-2.0",
    entry_points={"console_scripts": ["policy_node = car_rl_bridge.policy_node:main"]},
)
