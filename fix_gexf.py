"""Fix GEXF NoneType issue in graph_builder.py"""
with open('src\\graph_builder.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Show old lines 385-389 (0-indexed)
print("OLD LINES (385-389):")
for i, line in enumerate(lines[385:389], start=386):
    print(f"  {i}: {repr(line)}")

# Build replacement
new_block = [
    '    # Save as GEXF (for Gephi/network visualization tools)\n',
    '    # GEXF cannot serialize None values, so replace with empty strings\n',
    '    gexf_path = os.path.join(data_dir, "seed_graph.gexf")\n',
    '    G_gexf = G.copy()\n',
    '    for node in G_gexf.nodes():\n',
    '        for key in list(G_gexf.nodes[node].keys()):\n',
    '            if G_gexf.nodes[node][key] is None:\n',
    '                G_gexf.nodes[node][key] = ""\n',
    '    nx.write_gexf(G_gexf, gexf_path, encoding="utf-8")\n',
    '    print(f"Saved seed graph GEXF to {gexf_path}")\n',
]

# Replace lines 385-389 (0-indexed: 385-388) with new block
new_lines = lines[:385] + new_block + lines[389:]

with open('src\\graph_builder.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("Done. New GEXF section:")
with open('src\\graph_builder.py', 'r', encoding='utf-8') as f:
    content = f.read()
for i, line in enumerate(content.split('\n')[384:395], start=385):
    print(f"  {i}: {line}")