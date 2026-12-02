'''Exercises common error paths and stops generation on warnings.'''

import argparse
import nirfsg
import numpy as np
import sys
import warnings


def _report(scenario, exception):
    if isinstance(exception, nirfsg.errors.DriverError):
        print(f'{scenario}: DriverError {exception.code}: {exception.description}')
    else:
        print(f'{scenario}: {type(exception).__name__}: {exception}')


def example(resource_name, options):
    # 1. Report failures while opening the example session.
    try:
        with nirfsg.Session(resource_name='invalidModelSim', id_query=False, reset_device=False, options='Simulate=1, DriverSetup=Model:invalid_model'):
            print('Opening a session with an invalid model unexpectedly succeeded.')
    except nirfsg.Error as e:
        _report('Invalid model', e)

    with nirfsg.Session(resource_name=resource_name, id_query=False, reset_device=False, options=options) as session:
        # 2. Try to change a read-only property.
        try:
            session.instrument_model = ''
            print('Writing a read-only property unexpectedly succeeded.')
        except nirfsg.errors.DriverError as e:
            _report('Read-only property', e)
            print(f'  error_message({e.code}) = "{session.error_message(e.code)}"')

        # 3a. Try writing waveform data in an unsupported format.
        session.generation_mode = nirfsg.GenerationMode.ARB_WAVEFORM
        for data in (np.ones(1000, dtype=np.int32), [1 + 0j] * 1000):
            try:
                session.write_arb_waveform('badWaveform', data, False)
            except TypeError as e:
                _report(f'Waveform of type {type(data).__name__}', e)

        # 3b. Try loading three frequencies with only two S-parameter matrices.
        try:
            session.create_deembedding_sparameter_table_array('', 'badTable', np.array([1e9, 2e9, 3e9]), np.zeros((2, 2, 2), dtype=np.complex128), nirfsg.SparameterOrientation.PORT1_TOWARDS_DUT)
        except ValueError as e:
            _report('Mismatched S-parameter table', e)

        # 3c. Try setting a misspelled property.
        try:
            session.frequncy = 1e9
        except AttributeError as e:
            _report('Misspelled property', e)

        # 4. Report whether the device passes self-test.
        try:
            session.self_test()
            print('Self-test: passed')
        except nirfsg.errors.SelfTestError as e:
            print(f'Self-test: failed with code {e.code}: {e.message}')

        # 5. Stop generation on a warning instead of continuing.
        session.generation_mode = nirfsg.GenerationMode.CW
        session.configure_rf(1e9, -10.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error', nirfsg.DriverWarning)
            try:
                with session.initiate():
                    session.check_generation_status()
                print('Generation: no errors or warnings')
            except nirfsg.DriverWarning as w:
                print(f'Generation: warning raised as an exception: {w}')
            except nirfsg.Error as e:
                _report('Generation', e)


def _main(argsv):
    parser = argparse.ArgumentParser(description='Shows how to handle NI-RFSG errors and warnings.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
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
