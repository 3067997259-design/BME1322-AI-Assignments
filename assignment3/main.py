"""Reproduce experiments/figures: python -m assignment3.main all (repo root)."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .model_based import ModelBasedAgent
from .q_learning import QLearningAgent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATES = [f'B{i}' for i in range(1, 10)]
ACTIONS = ['w', 'g', 'i1', 'i2']


def environment_class():
    try:
        from glucose_env import GlucoseEnv
    except ImportError as exc:
        raise SystemExit('Place UNMODIFIED glucose_env.py beside assignment3/.') from exc
    return GlucoseEnv


def collect_data(plan):
    env_class = environment_class()
    data = []
    for i in range(plan['offline_episodes']):
        env = env_class(seed=plan['offline_environment_seed_base']+i)
        behavior = random.Random(plan['offline_action_seed_base']+i)
        state, done, episode = env.reset(), False, []
        while not done:
            action = behavior.choice(env.actions)
            ns, reward, done, _ = env.step(action)
            episode.append((state, action, reward, ns, done))
            state = ns
        data.append(episode)
    return data


def evaluate(policy, count, seed_base):
    """Greedy evaluation: pool post-action states, include terminal step."""
    env_class = environment_class()
    returns, lengths = [], []
    target_steps = total_steps = failures = initial_b1 = 0
    for i in range(count):
        env = env_class(seed=seed_base+i)
        state = env.reset()
        initial_b1 += state == 'B1'
        done, total, length = False, 0., 0
        # Initial B1 still requires a first action (official assignment p3).
        while not done:
            state, reward, done, _ = env.step(policy(state))
            total += reward
            length += 1
            target_steps += state == 'B3'
            failures += bool(done and state == 'B1')
        returns.append(total)
        lengths.append(length)
        total_steps += length
    sd = statistics.stdev(returns) if count > 1 else 0.
    return dict(episodes=count, mean_return=statistics.mean(returns), return_std=sd,
        return_se=sd/count**.5, target_fraction=target_steps/total_steps,
        target_steps=target_steps, total_steps=total_steps,
        b1_termination_rate=failures/count, b1_terminations=failures,
        initial_b1_episodes=initial_b1, mean_length=statistics.mean(lengths),
        episode_returns=returns)


def fit_pair(data, plan):
    model = ModelBasedAgent(STATES, ACTIONS, gamma=plan['gamma'])
    model.learn_model(data)
    model.run_value_iteration(plan['theta'], plan['max_value_iterations'])
    q = QLearningAgent(STATES, ACTIONS, gamma=plan['gamma'], alpha=plan['alpha'])
    q.learn(data)
    return model, q


def snapshot(model, q):
    return dict(
        model_policy={s:model.get_policy(s) for s in STATES},
        model_values={s:model.get_value(s) for s in STATES},
        model_q={s:{a:model._q_value(s,a,model.values) for a in ACTIONS} for s in STATES},
        q_policy={s:q.get_policy(s) for s in STATES},
        q_values={s:{a:q.get_q_value(s,a) for a in ACTIONS} for s in STATES},
        visits={s:{a:model.counts[(s,a)] for a in ACTIONS} for s in STATES},
        model_rewards={s:{a:model.get_reward(s,a) for a in ACTIONS} for s in STATES},
        model_transitions={s:{a:model.get_transition(s,a) for a in ACTIONS} for s in STATES},
        vi_iterations=model.iterations, vi_converged=model.converged,
        vi_deltas=model.deltas, q_updates=q.update_count,
        agreement_nonterminal=sum(model.get_policy(s)==q.get_policy(s) for s in STATES[1:])/8)


def terminal_sensitivity(data, plan):
    """Supplement only: empirical non-done continuation, not submitted Part A."""
    model = ModelBasedAgent(STATES, ACTIONS, gamma=plan['gamma'])
    model.learn_model(data)
    cont = {(s,a):dict.fromkeys(STATES,0) for s in STATES for a in ACTIONS}
    for episode in data:
        for s,a,r,ns,done in episode:
            if not done: cont[(s,a)][ns] += 1
    def q_value(s,a,values):
        n = model.counts[(s,a)]
        future = sum(cont[(s,a)][ns]/n*values[ns] for ns in STATES) if n else sum(values.values())/len(STATES)
        return model.get_reward(s,a)+plan['gamma']*future
    values = dict.fromkeys(STATES,0.)
    for _ in range(plan['max_value_iterations']):
        updated = {s:max(q_value(s,a,values) for a in ACTIONS) for s in STATES}
        delta = max(abs(updated[s]-values[s]) for s in STATES)
        values = updated
        if delta < plan['theta']: break
    policy = {s:max(ACTIONS,key=lambda a:q_value(s,a,values)) for s in STATES}
    return dict(label='supplement: empirical nonterminal continuation', policy=policy, values=values,
        evaluation=evaluate(policy.__getitem__,plan['evaluation_episodes'],plan['evaluation_environment_seed_base']))


def train_online(plan, seed, decay):
    env_class = environment_class()
    agent = QLearningAgent(STATES,ACTIONS,gamma=plan['gamma'],alpha=plan['alpha'],
        epsilon=plan['epsilon_initial'],epsilon_decay=plan['epsilon_decay_per_episode'],
        epsilon_min=plan['epsilon_min'],seed=plan['online_action_seed_base']+seed)
    returns, lengths, epsilons = [], [], []
    for i in range(plan['online_episodes_per_seed']):
        env = env_class(seed=plan['online_environment_seed_base']+seed*10000+i)
        state, done, total, length = env.reset(), False, 0., 0
        epsilons.append(agent.epsilon)
        while not done:
            a = agent.select_action(state)
            ns,r,done,_ = env.step(a)
            agent.update(state,a,r,ns,done)
            state, total, length = ns, total+r, length+1
        returns.append(total); lengths.append(length)
        if decay: agent.decay_exploration()
    return dict(seed=seed,returns=returns,lengths=lengths,epsilons=epsilons,
        total_transitions=sum(lengths),last_50_mean_return=statistics.mean(returns[-50:]),
        last_500_mean_return=statistics.mean(returns[-500:]),
        policy={s:agent.get_policy(s) for s in STATES},
        final_greedy_evaluation=evaluate(agent.get_policy,plan['evaluation_episodes'],plan['evaluation_environment_seed_base']))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(plan):
    started = time.perf_counter()
    data = collect_data(plan)
    print(f'Collected {len(data)} episodes, {sum(map(len,data))} transitions.',flush=True)
    result = dict(plan=plan,dataset_sha256=hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest(),
        dataset_transitions=sum(map(len,data)),dataset_length_mean=statistics.mean(map(len,data)),
        versions=dict(python=sys.version.split()[0],platform=platform.platform(),numpy=np.__version__,matplotlib=matplotlib.__version__),
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
            [HERE/'model_based.py',HERE/'q_learning.py',HERE/'main.py',HERE/'experiment_plan.json',ROOT/'glucose_env.py',ROOT/'sanity_check.py']},
        offline={},online={})
    for n in plan['ablation_prefixes']:
        model,q = fit_pair(data[:n],plan)
        row = snapshot(model,q)
        row['transitions'] = sum(map(len,data[:n]))
        for name,agent in [('model',model),('q',q)]:
            row[name+'_evaluation'] = evaluate(agent.get_policy,plan['evaluation_episodes'],plan['evaluation_environment_seed_base'])
        diff = np.array(row['model_evaluation']['episode_returns'])-np.array(row['q_evaluation']['episode_returns'])
        row['paired_return_difference'] = dict(mean=float(diff.mean()),se=float(diff.std(ddof=1)/len(diff)**.5))
        result['offline'][str(n)] = row
        print(f'Offline {n}: MB {row["model_evaluation"]["mean_return"]:.3f}, Q {row["q_evaluation"]["mean_return"]:.3f}',flush=True)
    result['terminal_sensitivity'] = terminal_sensitivity(data,plan)
    for condition in ('fixed','decay'):
        result['online'][condition] = []
        for seed in plan['online_seeds']:
            row = train_online(plan,seed,condition=='decay')
            result['online'][condition].append(row)
            print(f'Online {condition}, seed {seed}: final-50 {row["last_50_mean_return"]:.3f}',flush=True)
    result['elapsed_seconds'] = time.perf_counter()-started
    return result


def make_figures(result):
    out = HERE/'figures'; out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    colors = dict(model='#176b87',q='#d87731',fixed='#6873b6',decay='#14856b')
    full = result['offline']['2000']
    fig,ax = plt.subplots(figsize=(11,4.8),layout='constrained')
    x = np.arange(9)
    for i,a in enumerate(ACTIONS):
        bars=ax.bar(x+(i-1.5)*.2,[full['visits'][s][a] for s in STATES],.2,label=a)
        ax.bar_label(bars,fontsize=7,rotation=90,padding=3)
    ax.set(xticks=x,xticklabels=STATES,yscale='symlog',ylim=(0,15000),ylabel='Visit count (symlog scale)',title='Uniform random data: 2,000 episodes, 36 state-action pairs')
    ax.legend(ncol=4); fig.savefig(out/'visitation_counts.png'); plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    budgets=list(result['offline']); x=[int(n) for n in budgets]
    for route in ('model','q'):
        rows=[result['offline'][n][route+'_evaluation'] for n in budgets]
        axes[0].errorbar(x,[r['mean_return'] for r in rows],yerr=[1.96*r['return_se'] for r in rows],marker='o',label=route,color=colors[route],capsize=4)
        axes[1].plot(x,[100*r['target_fraction'] for r in rows],'o-',color=colors[route])
        axes[2].plot(x,[100*r['b1_termination_rate'] for r in rows],'o-',color=colors[route])
    for ax,title,ylabel in zip(axes,['Return (approx. 95% mean interval)','Time in B3','B1 termination'],['Undiscounted return','Executed steps (%)','Episodes (%)']):
        ax.set(title=title,xlabel='Training episodes (shared prefixes)',ylabel=ylabel,xticks=x); ax.grid(alpha=.2)
    axes[0].legend(); fig.savefig(out/'data_ablation.png'); plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,metric,title in zip(axes,['mean_return','target_fraction','b1_termination_rate'],['Mean undiscounted return','Time in B3 (%)','B1 termination (%)']):
        scale=1 if metric=='mean_return' else 100
        vals=[full[r+'_evaluation'][metric]*scale for r in ('model','q')]
        error=[1.96*full[r+'_evaluation']['return_se'] for r in ('model','q')] if metric=='mean_return' else None
        bars=ax.bar(['Model + VI','Q-Learning'],vals,color=[colors['model'],colors['q']],yerr=error,capsize=4)
        ax.bar_label(bars,fmt='%.2f',padding=5); ax.set_title(title); ax.margins(y=.25)
        if metric == 'b1_termination_rate': ax.set_ylim(0, max(1., max(vals)*1.3))
    fig.savefig(out/'offline_comparison.png'); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    window=result['plan']['rolling_window']
    for condition in ('fixed','decay'):
        rows=result['online'][condition]
        smooth=np.array([np.convolve(r['returns'],np.ones(window)/window,mode='valid') for r in rows])
        x=np.arange(window,len(rows[0]['returns'])+1); mean=smooth.mean(axis=0); sd=smooth.std(axis=0,ddof=1)
        for curve in smooth: axes[0].plot(x,curve,color=colors[condition],alpha=.17,linewidth=.7)
        axes[0].plot(x,mean,color=colors[condition],label=condition,linewidth=2)
        axes[0].fill_between(x,mean-sd,mean+sd,color=colors[condition],alpha=.12)
        axes[1].plot(np.arange(1,len(rows[0]['epsilons'])+1),rows[0]['epsilons'],color=colors[condition],label=condition)
    axes[0].set(title='Online behavior returns: 5 seeds, trailing window 50',xlabel='Training episode',ylabel='Undiscounted return')
    axes[1].set(title='Exploration rate used in each episode',xlabel='Training episode',ylabel='epsilon',ylim=(0,.33))
    axes[0].legend(title='Faint: seeds; band: +/- 1 seed SD'); axes[1].legend()
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(out/'online_exploration.png'); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    qtable=np.array([[full['q_values'][s][a] for a in ACTIONS] for s in STATES])
    im=axes[0].imshow(qtable,aspect='auto',cmap='RdYlBu')
    for i in range(9):
        for j in range(4): axes[0].text(j,i,f'{qtable[i,j]:.2f}',ha='center',va='center',fontsize=8)
    axes[0].set(xticks=range(4),xticklabels=ACTIONS,yticks=range(9),yticklabels=STATES,title='Offline Q table (single pass, alpha=0.5)')
    fig.colorbar(im,ax=axes[0],shrink=.8)
    axes[1].semilogy(range(1,len(full['vi_deltas'])+1),full['vi_deltas'],color=colors['model'])
    axes[1].axhline(result['plan']['theta'],color='gray',linestyle='--',label='theta=1e-4')
    axes[1].set(title='Synchronous value iteration convergence',xlabel='Full scan',ylabel='max |V_new - V_old|')
    axes[1].legend(); axes[1].grid(alpha=.2)
    fig.savefig(out/'q_and_convergence.png'); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('all','run','figures'),nargs='?',default='all')
    args=parser.parse_args(); path=HERE/'results'/'experiments.json'
    if args.command in ('all','run'):
        plan=json.loads((HERE/'experiment_plan.json').read_text(encoding='utf-8'))
        result=run(plan); path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else: result=json.loads(path.read_text(encoding='utf-8'))
    if args.command in ('all','figures'): make_figures(result)
    print(f'Results: {path}',flush=True)


if __name__=='__main__': main()
