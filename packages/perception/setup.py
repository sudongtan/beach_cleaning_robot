from setuptools import find_packages, setup

package_name = 'perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Frances Tan',
    maintainer_email='frances.tanx@gmail.com',
    description='Perception: /detections and /classify (baselines: ground truth)',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ground_truth_detector = perception.ground_truth_detector:main',
            'ground_truth_classifier = perception.ground_truth_classifier:main',
            'ground_truth_inspector = perception.ground_truth_inspector:main',
            'far_classical_detector = perception.far_classical_detector:main',
            'yoloe_detector = perception.yoloe_detector:main',
            'material_classifier = perception.material_classifier:main',
        ],
    },
)
