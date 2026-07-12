import json
import matplotlib.pyplot as plt
import pandas as pd

with open('training_state.json', 'r') as f:
    json_data = json.load(f)

log_history = json_data.get("log_history", [])

train_steps = []
train_losses = []
eval_steps = []
eval_losses = []
eval_accs = []

for entry in log_history:
    if "loss" in entry and "eval_loss" not in entry:
        train_steps.append(entry["step"])
        train_losses.append(entry["loss"])
    elif "eval_loss" in entry:
        eval_steps.append(entry["step"])
        eval_losses.append(entry["eval_loss"])

df_eval = pd.DataFrame({
    'Step (Thousands)': [s//1000 for s in eval_steps], 
    'Eval Loss': eval_losses
})
df_eval.to_csv('eval_metrics_parsed_hybrid_full.csv', index=False)

df_train = pd.DataFrame({'Step': train_steps, 'Training Loss': train_losses})
df_train.to_csv('training_loss_parsed_hybrid_full.csv', index=False)

fig, ax1 = plt.subplots(figsize=(12, 6))

color1 = 'tab:blue'
ax1.set_xlabel('Global Steps')
ax1.set_ylabel('Loss', color=color1)
ax1.plot(train_steps, train_losses, label='Training Loss', marker='', markersize=2, linestyle='-', alpha=0.5, color=color1)
ax1.plot(eval_steps, eval_losses, label='Eval Loss', marker='s', markersize=6, color='tab:red', linewidth=2)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True)


fig.tight_layout()  
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.9))
plt.title('Training Loss, Eval Loss vs. Steps (Hybrid Architecture)')
plt.savefig('loss_plot_hybrid.png')

print(f"Extracted {len(eval_steps)} eval steps and {len(train_steps)} train steps from JSON format.")
