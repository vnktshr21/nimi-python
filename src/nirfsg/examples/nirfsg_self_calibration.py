'''Performs a full self-calibration of an NI RF signal generator.'''

import argparse
import nirfsg
import sys


def _read_date(read):
    # Allow simulated sessions to report no calibration date.
    try:
        return read()
    except ValueError:
        return None


def example(resource_name, options):
    with nirfsg.Session(resource_name=resource_name, id_query=False, reset_device=False, options=options) as session:
        print(f'Before: last self-calibration {_read_date(session.get_self_cal_last_date_and_time) or "not available"}, at {session.get_self_calibration_temperature():.2f} C')
        print('Running self_cal(). This can take several minutes...')
        session.self_cal()
        print(f'After : last self-calibration {_read_date(session.get_self_cal_last_date_and_time) or "not available"}, at {session.get_self_calibration_temperature():.2f} C')


def _main(argsv):
    parser = argparse.ArgumentParser(description='Performs a full self-calibration of an NI-RFSG device.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-n', '--resource-name', default='PXI1Slot2', help='Resource name of the NI RF signal generator.')
    parser.add_argument('-op', '--option-string', default='', type=str, help='Option string for the session.')
    args = parser.parse_args(argsv)
    example(args.resource_name, args.option_string)


def main():
    _main(sys.argv[1:])


def test_example():
    options = {'simulate': True, 'driver_setup': {'Model': '5841', }, }
    example('simulated5841', options)


def test_main():
    cmd_line = ['--resource-name', 'simulated5841', '--option-string', 'Simulate=1, DriverSetup=Model:5841']
    _main(cmd_line)


if __name__ == '__main__':
    main()
