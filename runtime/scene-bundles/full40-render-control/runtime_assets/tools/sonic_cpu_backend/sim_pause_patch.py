"""Apply a checked, opt-in simulation pause gate to a generated SONIC source."""


def patch_simulation_pause(body):
    if 'SonicSimulationPause simulation_pause_' in body:
        raise ValueError('Simulation pause gate is already present')

    def once(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError(f'SONIC simulation pause patch anchor is not unique: {old[:100]!r}')
        body = body.replace(old, new, 1)

    once('#include "audio_thread/audio_thread.hpp"',
         '#include "audio_thread/audio_thread.hpp"\n#include "sim_pause.hpp"')
    once('    double time_;', '    SonicSimulationPause simulation_pause_;\n    double time_;')
    once('      // Initialize ChannelFactory',
         '      simulation_pause_.Load(networkInterface);\n\n      // Initialize ChannelFactory')
    once('        case ProgramState::CONTROL: {', '''        case ProgramState::CONTROL: {
          try {
            if (simulation_pause_.PollControl(state_logger_.get())) return;
          } catch (const std::exception& error) {
            std::cerr << "[SimulationPause] FAIL CLOSED: " << error.what() << std::endl;
            operator_state.stop = true;
            return;
          }''')
    once('    void Planner() {\n      if (operator_state.stop) { return; }',
         '''    void Planner() {
      if (operator_state.stop) { return; }
      auto simulation_pause_planner_lease = simulation_pause_.PlannerLease();
      if (simulation_pause_.Paused()) return;''')
    once('          if (logging_counter_ % 50 == 0) {', '''          try {
            simulation_pause_.ControlCompleted(state_logger_.get(), body_q_action);
          } catch (const std::exception& error) {
            std::cerr << "[SimulationPause] FAIL CLOSED: " << error.what() << std::endl;
            operator_state.stop = true;
            return;
          }

          if (logging_counter_ % 50 == 0) {''')
    return body
