'''Checks whether the power level returns to its default and the loaded waveform survives a selective reset.'''

import argparse
import nirfsg
import numpy as np
import sys

KEEP_CHOICES = [name for name in nirfsg.ResetWithOptionsStepsToOmit.__members__ if name != 'NONE']


def example(resource_name, options, keep):
    with nirfsg.Session(resource_name=resource_name, id_query=False, reset_device=False, options=options) as session:
        session.generation_mode = nirfsg.GenerationMode.ARB_WAVEFORM
        default_power_level = session.power_level
        session.power_level = default_power_level + 10.0
        session.write_arb_waveform('myWaveform', np.ones(1000, dtype=np.complex64), False)
        print(f'Before reset: power level {session.power_level} dBm, waveform exists: {session.check_if_waveform_exists("myWaveform")}')

        steps_to_omit = nirfsg.ResetWithOptionsStepsToOmit.NONE
        for item in keep:
            steps_to_omit |= nirfsg.ResetWithOptionsStepsToOmit[item]
        session.reset_with_options(steps_to_omit)
        print(f'After reset_with_options({steps_to_omit!r}): power level {session.power_level} dBm (default {default_power_level} dBm), '
              f'waveform exists: {session.check_if_waveform_exists("myWaveform")}')


def _main(argsv):
    parser = argparse.ArgumentParser(description='Resets an NI-RFSG session while keeping selected items.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-n', '--resource-name', default='PXI1Slot2', help='Resource name of the NI RF signal generator.')
    parser.add_argument('-k', '--keep', default=['WAVEFORMS', 'ROUTES'], nargs='*', choices=KEEP_CHOICES, type=str.upper, help='Items to keep through the reset.')
    parser.add_argument('-op', '--option-string', default='', type=str, help='Option string for the session.')
    args = parser.parse_args(argsv)
    example(args.resource_name, args.option_string, args.keep)


def main():
    _main(sys.argv[1:])


def test_example():
    options = {'simulate': True, 'driver_setup': {'Model': '5841', }, }
    example('simulated5841', options, ['WAVEFORMS', 'ROUTES'])
    example('simulated5841', options, [])


def test_main():
    cmd_line = ['--resource-name', 'simulated5841', '--option-string', 'Simulate=1, DriverSetup=Model:5841']
    _main(cmd_line)


if __name__ == '__main__':
    main()
