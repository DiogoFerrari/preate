from setuptools import setup

setup(
    name='preate',
    url='https://github.com/DiogoFerrari/preate',
    author='Diogo Ferrari',
    author_email='diogoferrari@gmail.com',
    # Needed to actually package something
    packages=['preate'],
    # Needed for dependencies
    install_requires=[
        'matplotlib',
        'numpy',
        'pandas',
        'polars',
        'scipy',
        'tidypolars4sci',
    ],
    # *strongly* suggested for sharing
    version='1.000',
    # The license can be anything you like
    license='MIT',
    description='Pre-exposure Strata Average Treatment Effects',
)
