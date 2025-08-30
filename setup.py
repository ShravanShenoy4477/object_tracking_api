from setuptools import find_packages, setup

package_name = 'object_tracking_api'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(include=['object_tracking_api', 'object_tracking_api.*']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shravan Shenoy',
    maintainer_email='shenoysh@usc.edu',
    description='YOLO + SAM2 tracking pipeline to play soccer',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'yolo_sam_ros_node = object_tracking_api.src.yolo_sam_ros_node:main',
        ],
    },
)
