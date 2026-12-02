'''Compares requested I/Q rates with the rates achieved by the device.'''

import argparse
import nirfsg
import sys


def example(resource_name, options, sample_clock_source, sample_clock_mode, requested_iq_rates):
    with nirfsg.Session(resource_name=resource_name, id_query=False, reset_device=False, options=options) as session:
        session.generation_mode = nirfsg.GenerationMode.ARB_WAVEFORM
        session.arb_sample_clock_source = nirfsg.ArbSampleClockSource[sample_clock_source]
        if sample_clock_source == 'ONBOARD_CLOCK':
            session.arb_onboard_sample_clock_mode = nirfsg.ArbOnboardSampleClockMode[sample_clock_mode]

        print(f'Sample Clock source: {sample_clock_source}, mode: {sample_clock_mode}')
        print(f'{"requested I/Q rate":>20} {"actual I/Q rate":>20} {"difference":>12} {"Sample Clock rate":>20}')
        for requested in requested_iq_rates:
            session.iq_rate = requested
            actual = session.iq_rate
            difference_ppm = (actual - requested) / requested * 1e6
            print(f'{requested:>17.3f} Hz {actual:>17.3f} Hz {difference_ppm:>8.1f} ppm {session.arb_sample_clock_rate:>17.3f} Hz')


def _main(argsv):
    parser = argparse.ArgumentParser(description='Shows how NI-RFSG coerces requested I/Q rates for the selected Sample Clock settings.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-n', '--resource-name', default='PXI1Slot2', help='Resource name of the NI RF signal generator.')
    parser.add_argument('-cs', '--sample-clock-source', default='ONBOARD_CLOCK', choices=nirfsg.ArbSampleClockSource.__members__.keys(), type=str.upper, help='Sample Clock source. Vector signal transceivers support only ONBOARD_CLOCK.')
    parser.add_argument('-cm', '--sample-clock-mode', default='DIVIDE_DOWN', choices=nirfsg.ArbOnboardSampleClockMode.__members__.keys(), type=str.upper, help='Onboard Sample Clock mode. Vector signal transceivers support only DIVIDE_DOWN.')
    parser.add_argument('-r', '--requested-iq-rates', default=[1e6, 3.3e6, 10e6, 12.345678e6, 100e6], type=float, nargs='+', help='I/Q rates to request, in samples per second.')
    parser.add_argument('-op', '--option-string', default='', type=str, help='Option string for the session.')
    args = parser.parse_args(argsv)
    example(args.resource_name, args.option_string, args.sample_clock_source, args.sample_clock_mode, args.requested_iq_rates)


def main():
    _main(sys.argv[1:])


def test_example():
    options = {'simulate': True, 'driver_setup': {'Model': '5841', }, }
    example('simulated5841', options, 'ONBOARD_CLOCK', 'DIVIDE_DOWN', [1e6, 12.345678e6])


def test_main():
    cmd_line = ['--resource-name', 'simulated5841', '--option-string', 'Simulate=1, DriverSetup=Model:5841']
    _main(cmd_line)


if __name__ == '__main__':
    main()
