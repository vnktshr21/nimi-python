'''Compares instrument information and generates a tone on several simulated NI-RFSG models.'''

import argparse
import nirfsg
import sys

# Model-specific options for the simulated sessions in this example.
EXTRA_DRIVER_SETUP = {
    '5842': {'LO': '5655'},
}


def _options(model, option_format):
    driver_setup = dict({'Model': model}, **EXTRA_DRIVER_SETUP.get(model, {}))
    if option_format == 'DICT':
        return {'simulate': True, 'driver_setup': driver_setup}
    return 'Simulate=1, DriverSetup=' + '; '.join(f'{tag}:{value}' for tag, value in driver_setup.items())


def example(models, option_format, power_level):
    for model in models:
        options = _options(model, option_format)
        print(f'--- Model {model}, options: {options!r}')
        with nirfsg.Session(resource_name=f'Simulated{model}', id_query=False, reset_device=False, options=options) as session:
            max_number_waveforms, waveform_quantum, min_waveform_size, max_waveform_size = session.query_arb_waveform_capabilities()
            print(f'  instrument model : {session.instrument_model}')
            print(f'  serial number    : {session.serial_number}')
            print(f'  available ports  : {session.available_ports}')
            print(f'  waveforms        : up to {max_number_waveforms}, {min_waveform_size} to {max_waveform_size} samples, quantum {waveform_quantum}')

            # Use each model's default frequency for the tone.
            default_frequency = session.frequency
            session.generation_mode = nirfsg.GenerationMode.CW
            session.configure_rf(default_frequency, power_level)
            with session.initiate():
                session.check_generation_status()
            print(f'  generated a CW tone at {default_frequency / 1e6} MHz')


def _main(argsv):
    parser = argparse.ArgumentParser(description='Opens simulated NI-RFSG devices using string or dictionary options.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-m', '--models', default=['5840', '5841', '5842', '5831'], nargs='+', help='Models to simulate.')
    parser.add_argument('-of', '--option-format', default='DICT', choices=['DICT', 'STRING'], type=str.upper, help='Pass the options as a dictionary or as a string.')
    parser.add_argument('-p', '--power-level', default=-10.0, type=float, help='Power level in dBm.')
    args = parser.parse_args(argsv)
    example(args.models, args.option_format, args.power_level)


def main():
    _main(sys.argv[1:])


def test_example():
    example(['5841', '5842'], 'STRING', -10.0)


def test_main():
    _main([])


if __name__ == '__main__':
    main()
