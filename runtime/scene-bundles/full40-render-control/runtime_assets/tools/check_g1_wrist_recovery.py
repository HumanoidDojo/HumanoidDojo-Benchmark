"""Legacy entry point: wrist timeout was replaced by SONIC-native joint limits.

Runs the current native PD/limit regression, including the old wrist failure
poses. Use --output-dir <new-directory> as with check_g1_sonic_arm_limits.py.
"""
from check_g1_sonic_arm_limits import main

if __name__ == '__main__':
    main()
