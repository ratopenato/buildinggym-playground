PYTHON ?= /opt/anaconda3/envs/buildinggym/bin/python
TAG ?= dynamic-target-benchmark
PPO_PROFILE ?= stable_benchmark
TOP_K ?= 5
DQN_TOTAL_EPOCH ?=
PPO_TOTAL_EPOCH ?=

.PHONY: benchmark-dynamic

benchmark-dynamic:
	ENERGYPLUS_ROOT=$${ENERGYPLUS_ROOT:-/Applications/EnergyPlus-25-2-0} $(PYTHON) train_dqn_dynamic.py --tag $(TAG) $(if $(DQN_TOTAL_EPOCH),--total-epoch $(DQN_TOTAL_EPOCH),)
	ENERGYPLUS_ROOT=$${ENERGYPLUS_ROOT:-/Applications/EnergyPlus-25-2-0} $(PYTHON) train_ppo_dynamic.py --tag $(TAG) --profile $(PPO_PROFILE) $(if $(PPO_TOTAL_EPOCH),--total-epoch $(PPO_TOTAL_EPOCH),)
	ENERGYPLUS_ROOT=$${ENERGYPLUS_ROOT:-/Applications/EnergyPlus-25-2-0} $(PYTHON) eval_dqn_dynamic.py --tag $(TAG) --top-k $(TOP_K)
	ENERGYPLUS_ROOT=$${ENERGYPLUS_ROOT:-/Applications/EnergyPlus-25-2-0} $(PYTHON) eval_ppo_dynamic.py --tag $(TAG) --top-k $(TOP_K)
	ENERGYPLUS_ROOT=$${ENERGYPLUS_ROOT:-/Applications/EnergyPlus-25-2-0} $(PYTHON) plot_dynamic_target_benchmark.py --tag $(TAG)
