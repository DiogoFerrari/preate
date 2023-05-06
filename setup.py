from setuptools import setup

setup(
    name='pewate',
    url='https://github.com/DiogoFerrari/pewate',
    author='Diogo Ferrari',
    author_email='diogoferrari@gmail.com',
    # Needed to actually package something
    packages=['pewate'],
    # Needed for dependencies
    install_requires=[],
    # *strongly* suggested for sharing
    version='0.001',
    # The license can be anything you like
    license='MIT',
    description='Pre-exposure Weighted Average Causal Effect',
)
