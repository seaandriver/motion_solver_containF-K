using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class MotionLauncher
{
    [STAThread]
    private static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        string appDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(appDir, "run_motion.py");
        if (!File.Exists(script))
        {
            ShowError("找不到 run_motion.py。\n\n请把整个“运动求解器”文件夹一起拷贝，不要只拷贝 exe。");
            return 1;
        }

        string pythonw = FindPython(true);
        string python = FindPython(false);
        if (pythonw == null && python == null)
        {
            ShowError(
                "没有找到 Python 3。\n\n" +
                "请先安装 Python 3（安装时勾选 “Add Python to PATH”），\n" +
                "或者把整个“运动求解器”文件夹放到已安装 Python 的电脑上再双击。");
            return 2;
        }

        string checkExe = python != null ? python : pythonw;
        string checkError;
        if (!CheckDependencies(checkExe, appDir, out checkError))
        {
            string requirements = Path.Combine(appDir, "requirements.txt");
            ShowError(
                "运行本程序需要 Python 3 自带的 tkinter，以及 numpy。\n\n" +
                checkError + "\n\n" +
                "请在该电脑的命令行运行：\n" +
                Quote(checkExe) + " -m pip install -r " + Quote(requirements) + "\n\n" +
                "（matplotlib 可选；没有它时曲线会保存成 SVG 再打开。）");
            return 3;
        }

        string runner = pythonw != null ? pythonw : python;
        ProcessStartInfo psi = new ProcessStartInfo();
        psi.FileName = runner;
        psi.Arguments = Quote(script) + JoinArgs(args);
        psi.WorkingDirectory = appDir;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        psi.WindowStyle = ProcessWindowStyle.Hidden;
        try
        {
            Process.Start(psi);
            return 0;
        }
        catch (Exception ex)
        {
            ShowError("启动 Python 失败：\n" + ex.Message);
            return 4;
        }
    }

    private static bool CheckDependencies(string exe, string appDir, out string error)
    {
        error = "";
        ProcessStartInfo psi = new ProcessStartInfo();
        psi.FileName = exe;
        psi.Arguments = "-c \"import tkinter, numpy\"";
        psi.WorkingDirectory = appDir;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        psi.RedirectStandardOutput = true;
        psi.RedirectStandardError = true;
        try
        {
            using (Process p = Process.Start(psi))
            {
                string stdout = p.StandardOutput.ReadToEnd();
                string stderr = p.StandardError.ReadToEnd();
                if (!p.WaitForExit(30000))
                {
                    try { p.Kill(); } catch { }
                    error = "依赖检查超时（30 s）。";
                    return false;
                }
                if (p.ExitCode != 0)
                {
                    string text = (stderr + "\n" + stdout).Trim();
                    if (text.Length == 0)
                        text = "import tkinter, numpy 失败（退出码 " + p.ExitCode + "）。";
                    error = text;
                    return false;
                }
            }
            return true;
        }
        catch (Exception ex)
        {
            error = "无法运行 Python 依赖检查：\n" + ex.Message;
            return false;
        }
    }

    private static string FindPython(bool windowless)
    {
        string[] names = windowless
            ? new string[] { "pythonw.exe", "pyw.exe" }
            : new string[] { "python.exe", "py.exe" };

        foreach (string name in names)
        {
            string hit = FindOnPath(name);
            if (hit != null) return hit;
        }

        List<string> roots = new List<string>();
        AddRoot(roots, "LOCALAPPDATA", "Programs\\Python");
        AddRoot(roots, "USERPROFILE", "AppData\\Local\\Programs\\Python");
        AddRoot(roots, "ProgramFiles", "Python");
        AddRoot(roots, "ProgramFiles(x86)", "Python");
        string sysDrive = Environment.GetEnvironmentVariable("SystemDrive");
        if (!String.IsNullOrEmpty(sysDrive))
            roots.Add(sysDrive + "\\Python");

        string[] drives = new string[] { "C:\\", "D:\\", "E:\\" };
        foreach (string drive in drives)
        {
            roots.Add(drive);
            roots.Add(Path.Combine(drive, "Program Files"));
            roots.Add(Path.Combine(drive, "Program Files (x86)"));
        }

        foreach (string root in roots)
        {
            if (String.IsNullOrEmpty(root) || !Directory.Exists(root)) continue;
            try
            {
                string[] dirs = Directory.GetDirectories(root, "Python*");
                Array.Sort(dirs, delegate(string a, string b)
                {
                    int byLength = b.Length.CompareTo(a.Length);
                    if (byLength != 0) return byLength;
                    return StringComparer.OrdinalIgnoreCase.Compare(b, a);
                });
                foreach (string dir in dirs)
                {
                    foreach (string name in names)
                    {
                        string candidate = Path.Combine(dir, name);
                        if (File.Exists(candidate)) return candidate;
                    }
                }
            }
            catch { }
        }

        string[] all = new string[] { "pythonw.exe", "python.exe", "pyw.exe", "py.exe" };
        foreach (string name in all)
        {
            string hit = FindOnPath(name);
            if (hit != null) return hit;
        }
        return null;
    }

    private static void AddRoot(List<string> roots, string envName, string sub)
    {
        string baseDir = Environment.GetEnvironmentVariable(envName);
        if (!String.IsNullOrEmpty(baseDir))
            roots.Add(Path.Combine(baseDir, sub));
    }

    private static string FindOnPath(string name)
    {
        string path = Environment.GetEnvironmentVariable("PATH");
        if (String.IsNullOrEmpty(path)) return null;
        string[] parts = path.Split(';');
        foreach (string raw in parts)
        {
            string dir = raw.Trim().Trim('"');
            if (dir.Length == 0) continue;
            if (dir.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) >= 0) continue;
            try
            {
                string candidate = Path.Combine(dir, name);
                if (File.Exists(candidate)) return candidate;
            }
            catch { }
        }
        return null;
    }

    private static string JoinArgs(string[] args)
    {
        if (args == null || args.Length == 0) return "";
        StringBuilder sb = new StringBuilder();
        foreach (string arg in args)
        {
            sb.Append(' ');
            sb.Append(Quote(arg));
        }
        return sb.ToString();
    }

    private static string Quote(string value)
    {
        return "\"" + value + "\"";
    }

    private static void ShowError(string message)
    {
        MessageBox.Show(message, "运动求解器", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}
