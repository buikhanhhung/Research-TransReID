import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import subprocess
import os
import threading
import sys

class GradCAMGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Grad-CAM Visualizer for TransReID")
        self.root.geometry("600x650")

        # Defaults provided by user
        self.default_config = "configs/Market/vit_transreid_stride.yml"
        self.default_weight = "../logs/market_vit_transreid_stride/transformer_120.pth"
        self.default_source = "data/Market-1501-v15.09.15/query/0001_c1s1_001051_00.jpg"
        self.default_gallery = "data/Market-1501-v15.09.15/bounding_box_test"
        self.default_output = "vis_retrieval"
        
        self.create_widgets()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Style
        style = ttk.Style()
        style.configure('TButton', font=('Helvetica', 10))
        style.configure('TLabel', font=('Helvetica', 10))

        # --- Configuration Section ---
        config_frame = ttk.LabelFrame(main_frame, text="Configuration", padding="10")
        config_frame.pack(fill=tk.X, pady=5)

        # Config File
        ttk.Label(config_frame, text="Config File:").grid(row=0, column=0, sticky=tk.W)
        self.config_var = tk.StringVar(value=self.default_config)
        ttk.Entry(config_frame, textvariable=self.config_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(config_frame, text="Browse", command=lambda: self.browse_file(self.config_var)).grid(row=0, column=2)

        # Weight File
        ttk.Label(config_frame, text="Weight File:").grid(row=1, column=0, sticky=tk.W)
        self.weight_var = tk.StringVar(value=self.default_weight)
        ttk.Entry(config_frame, textvariable=self.weight_var, width=50).grid(row=1, column=1, padx=5)
        ttk.Button(config_frame, text="Browse", command=lambda: self.browse_file(self.weight_var)).grid(row=1, column=2)

        # --- Input Section ---
        input_frame = ttk.LabelFrame(main_frame, text="Input Images", padding="10")
        input_frame.pack(fill=tk.X, pady=5)

        # Source Image
        ttk.Label(input_frame, text="Source Image (Query):").grid(row=0, column=0, sticky=tk.W)
        self.source_var = tk.StringVar(value=self.default_source)
        ttk.Entry(input_frame, textvariable=self.source_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(input_frame, text="Browse", command=lambda: self.browse_file(self.source_var)).grid(row=0, column=2)

        # Target Image (Optional)
        ttk.Label(input_frame, text="Target Image (Optional):").grid(row=1, column=0, sticky=tk.W)
        self.target_var = tk.StringVar()
        ttk.Entry(input_frame, textvariable=self.target_var, width=50).grid(row=1, column=1, padx=5)
        ttk.Button(input_frame, text="Browse", command=lambda: self.browse_file(self.target_var)).grid(row=1, column=2)

        # Gallery Dir (Optional)
        ttk.Label(input_frame, text="Gallery Dir (Optional):").grid(row=2, column=0, sticky=tk.W)
        self.gallery_var = tk.StringVar(value=self.default_gallery)
        ttk.Entry(input_frame, textvariable=self.gallery_var, width=50).grid(row=2, column=1, padx=5)
        ttk.Button(input_frame, text="Browse", command=lambda: self.browse_dir(self.gallery_var)).grid(row=2, column=2)

        # --- Settings Section ---
        settings_frame = ttk.LabelFrame(main_frame, text="Settings", padding="10")
        settings_frame.pack(fill=tk.X, pady=5)

        # Threshold
        ttk.Label(settings_frame, text="Similarity Threshold:").grid(row=0, column=0, sticky=tk.W)
        self.threshold_var = tk.DoubleVar(value=0.8)
        ttk.Entry(settings_frame, textvariable=self.threshold_var, width=10).grid(row=0, column=1, sticky=tk.W, padx=5)

        # Limit
        ttk.Label(settings_frame, text="Limit:").grid(row=0, column=2, sticky=tk.W)
        self.limit_var = tk.IntVar(value=3)
        ttk.Entry(settings_frame, textvariable=self.limit_var, width=10).grid(row=0, column=3, sticky=tk.W, padx=5)

        # Custom Method
        ttk.Label(settings_frame, text="Method:").grid(row=0, column=4, sticky=tk.W)
        self.method_var = tk.StringVar(value="gradcam")
        self.method_combo = ttk.Combobox(settings_frame, textvariable=self.method_var, values=["gradcam", "eigencam"], width=10, state="readonly")
        self.method_combo.grid(row=0, column=5, sticky=tk.W, padx=5)

        # Output Path
        ttk.Label(settings_frame, text="Output Path (Prefix):").grid(row=1, column=0, sticky=tk.W)
        self.output_var = tk.StringVar(value=self.default_output)
        ttk.Entry(settings_frame, textvariable=self.output_var, width=50).grid(row=1, column=1, columnspan=3, sticky=tk.W, padx=5)

        # --- Actions ---
        action_frame = ttk.Frame(main_frame, padding="10")
        action_frame.pack(fill=tk.X, pady=10)

        self.run_btn = ttk.Button(action_frame, text="RUN VISUALIZATION", command=self.run_script)
        self.run_btn.pack(fill=tk.X, ipady=10)

        # Log Area
        ttk.Label(main_frame, text="Log Output:").pack(anchor=tk.W)
        self.log_text = tk.Text(main_frame, height=10, width=70)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def browse_file(self, var):
        filename = filedialog.askopenfilename()
        if filename:
            var.set(filename)

    def browse_dir(self, var):
        dirname = filedialog.askdirectory()
        if dirname:
            var.set(dirname)

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def run_script(self):
        # Build command
        cmd = [sys.executable, "visualize_gradcam.py"]
        
        # Validation
        if not self.config_var.get():
            messagebox.showerror("Error", "Config file is required")
            return
        if not self.weight_var.get():
            messagebox.showerror("Error", "Weight file is required")
            return
        if not self.source_var.get():
            messagebox.showerror("Error", "Source image is required")
            return

        cmd.extend(["--config_file", self.config_var.get()])
        cmd.extend(["--weight", self.weight_var.get()])
        cmd.extend(["--source_img", self.source_var.get()])
        cmd.extend(["--method", self.method_var.get()])
        
        if self.target_var.get():
            cmd.extend(["--target_img", self.target_var.get()])
        
        if self.gallery_var.get():
            cmd.extend(["--gallery_dir", self.gallery_var.get()])

        cmd.extend(["--similarity_threshold", str(self.threshold_var.get())])
        cmd.extend(["--limit", str(self.limit_var.get())])
        cmd.extend(["--output_path", self.output_var.get()])

        self.log("Running command: " + " ".join(cmd))
        self.run_btn.config(state=tk.DISABLED)

        # Thread for non-blocking UI
        threading.Thread(target=self.execute_command, args=(cmd,)).start()

    def execute_command(self, cmd):
        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, universal_newlines=True)
            
            # Read stdout
            for line in process.stdout:
                self.root.after(0, self.log, line.strip())
            
            # Read stderr
            for line in process.stderr:
                self.root.after(0, self.log, "ERROR: " + line.strip())

            process.wait()
            self.root.after(0, lambda: messagebox.showinfo("Done", "Processing Complete"))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.root.after(0, lambda: self.run_btn.config(state=tk.NORMAL))

if __name__ == "__main__":
    root = tk.Tk()
    # Optional: Set icon if available
    # root.iconbitmap('icon.ico') 
    app = GradCAMGUI(root)
    root.mainloop()
