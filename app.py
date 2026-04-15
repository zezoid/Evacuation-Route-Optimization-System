import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk, ImageEnhance
import numpy as np
import heapq
import matplotlib.pyplot as plt

# -------------------------
# SETTINGS
# -------------------------
SIZE = 200
DISPLAY = 500

# -------------------------
# GLOBALS
# -------------------------
grid = None
img_display = None
start = None
exits = []

# -------------------------
# LOAD IMAGE
# -------------------------
def load_image():
    global grid, img_display, start, exits

    path = filedialog.askopenfilename()
    if not path:
        return

    img = Image.open(path).convert("L")
    img = img.resize((SIZE, SIZE))

    # improve contrast
    img = ImageEnhance.Contrast(img).enhance(2.0)

    img_np = np.array(img)

    # simple threshold
    grid = (img_np > np.mean(img_np)).astype(int)

    # invert if needed
    if np.sum(grid) < grid.size // 2:
        grid = 1 - grid

    # display
    display_img = Image.fromarray(img_np).resize((DISPLAY, DISPLAY))
    img_display = ImageTk.PhotoImage(display_img)
    canvas.create_image(0, 0, anchor="nw", image=img_display)

    start = None
    exits = []
    output.insert(tk.END, "✅ Loaded\n")

# -------------------------
# CLICK
# -------------------------
def click(event):
    global start, exits

    if grid is None:
        return

    x = int(event.y * (SIZE / DISPLAY))
    y = int(event.x * (SIZE / DISPLAY))

    if grid[x][y] == 0:
        output.insert(tk.END, "❌ obstacle\n")
        return

    if event.num == 1:
        start = (x, y)
        output.insert(tk.END, f"Start: {start}\n")

    elif event.num == 3:
        exits.append((x, y))
        output.insert(tk.END, f"Exit: {(x,y)}\n")

# -------------------------
# DIJKSTRA ALL
# -------------------------
def dijkstra(start):
    pq = [(0, start)]
    dist = {start: 0}
    parent = {}

    while pq:
        d, (x, y) = heapq.heappop(pq)

        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx, ny = x+dx, y+dy

            if 0 <= nx < SIZE and 0 <= ny < SIZE and grid[nx][ny] == 1:
                nd = d + 1

                if (nx, ny) not in dist or nd < dist[(nx, ny)]:
                    dist[(nx, ny)] = nd
                    parent[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (nd, (nx, ny)))

    return parent, dist

# -------------------------
# PATH
# -------------------------
def build_path(parent, end):
    path = []
    node = end

    while node != start:
        path.append(node)
        node = parent[node]

    path.append(start)
    return path[::-1]

# -------------------------
# DRAW CLEAN
# -------------------------
def draw(paths):
    img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    img[grid == 1] = [255,255,255]
    img[grid == 0] = [0,0,0]

    # best path
    for x,y in paths[0][1]:
        img[x,y] = [255,0,0]

    # alternatives (light)
    for _, path, _ in paths[1:]:
        for x,y in path:
            if (img[x,y] == [255,0,0]).all():
                continue
            img[x,y] = [200,200,0]

    # start + exits
    sx, sy = start
    img[sx,sy] = [0,255,0]

    for ex,ey in exits:
        img[ex,ey] = [0,0,255]

    plt.imshow(img)
    plt.title("Best + Alternative Paths")
    plt.axis('off')
    plt.show()

# -------------------------
# FIND
# -------------------------
def find():
    if not start or not exits:
        return

    parent, dist = dijkstra(start)

    paths = []

    for ex in exits:
        if ex in dist:
            p = build_path(parent, ex)
            paths.append((ex, p, dist[ex]))

    if not paths:
        output.insert(tk.END, "No path\n")
        return

    paths.sort(key=lambda x: x[2])

    output.insert(tk.END, "\n--- RESULTS ---\n")
    for i,(ex,_,d) in enumerate(paths):
        output.insert(tk.END, f"{i+1}. {ex} → {d}\n")

    draw(paths)

# -------------------------
# RESET
# -------------------------
def reset():
    global start, exits
    start = None
    exits = []
    output.insert(tk.END, "Reset\n")

# -------------------------
# GUI
# -------------------------
root = tk.Tk()
root.title("Evacuation Planner (Clean)")

tk.Button(root, text="Load", command=load_image).pack()
tk.Button(root, text="Find", command=find).pack()
tk.Button(root, text="Reset", command=reset).pack()

canvas = tk.Canvas(root, width=DISPLAY, height=DISPLAY)
canvas.pack()

canvas.bind("<Button-1>", click)
canvas.bind("<Button-3>", click)

output = tk.Text(root, height=8)
output.pack()

root.mainloop()