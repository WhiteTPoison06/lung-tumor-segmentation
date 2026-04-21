import numpy as np
import matplotlib.pyplot as plt

# Sample data for demonstrations
np.random.seed(42)

print("Generating 3 matplotlib plots...")

# Plot 1: Line plot (Sine wave)
x1 = np.linspace(0, 10, 100)
y1 = np.sin(x1)
plt.figure(figsize=(8, 5))
plt.plot(x1, y1, 'b-', linewidth=2, label='sin(x)')
plt.title('Plot 1: Sine Wave Line Plot')
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('plot1_line.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved plot1_line.png")

# Plot 2: Bar chart (Sample sales data)
categories = ['Product A', 'Product B', 'Product C', 'Product D']
sales = [25, 40, 30, 35]
plt.figure(figsize=(8, 5))
plt.bar(categories, sales, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'], alpha=0.7)
plt.title('Plot 2: Sales Bar Chart')
plt.ylabel('Sales ($K)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('plot2_bar.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved plot2_bar.png")

# Plot 3: Scatter plot (Correlated random data)
n = 100
x3 = np.random.randn(n)
y3 = 2 * x3 + np.random.randn(n) * 0.5
plt.figure(figsize=(8, 5))
plt.scatter(x3, y3, alpha=0.6, color='purple', s=50)
plt.title('Plot 3: Scatter Plot (Correlated Data)')
plt.xlabel('X values')
plt.ylabel('Y values')
plt.grid(True, alpha=0.3)
z = np.polyfit(x3, y3, 1)
plt.plot(x3, np.polyval(z, x3), 'r--', label=f'Fit: y = {z[0]:.2f}x + {z[1]:.2f}')
plt.legend()
plt.tight_layout()
plt.savefig('plot3_scatter.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved plot3_scatter.png")
print("All 3 plots generated successfully!")
