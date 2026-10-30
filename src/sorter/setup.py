from setuptools import find_packages, setup

setup(
    name="sorter",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/sorter"]),
        ("share/sorter", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["sorter = sorter.node:main"]},
)
