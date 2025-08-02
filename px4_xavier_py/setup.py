from setuptools import find_packages, setup

package_name = 'px4_xavier_py'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Junjie Gao',
    maintainer_email='junjieg2@illinois.edu',
    description='package to establish bi-directional communication between Nvidia Xavier and PX4',
    license='Apache-2.0',
    # tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'talker = px4_xavier_py.publisher_member_function:main',
            'offboard_control = px4_xavier_py.offboard_control:main',
            'offboard_control_sheng = px4_xavier_py.offboard_control_sheng:main'
        ],
    },
)
