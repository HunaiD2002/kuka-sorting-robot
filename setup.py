from glob import glob
from setuptools import setup

name = 'kuka_pick_place'
folders = ['launch', 'config', 'urdf', 'worlds', 'rviz', 'moveit',
           'meshes', 'meshes/visual', 'meshes/collision']

setup(
    name=name,
    version='2.0.0',
    packages=[name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{name}']),
        (f'share/{name}', ['package.xml']),
        *[(f'share/{name}/{d}', [f for f in glob(f'{d}/*.*')])
          for d in folders],
        (f'share/{name}/meshes', ['meshes/LICENSE']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Hunaid Barodawala',
    maintainer_email='hunaidbarodawala2002@gmail.com',
    description='KUKA KR 6 R900 sixx sorting blocks in Gazebo with ROS 2.',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'sort = kuka_pick_place.apps:sort',
        'chat = kuka_pick_place.apps:chat',
        'benchmark = kuka_pick_place.apps:benchmark']},
)
