import os
import platform
import subprocess
import sys


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, shell=True, timeout=25)
        return out.stdout.strip()
    except Exception:
        return ''


def ps(query):
    return run('powershell -NoProfile -Command "%s"' % query)


def cpu_info():
    info = {}
    if platform.system() == 'Windows':
        name = ps("(Get-CimInstance Win32_Processor).Name")
        cores = ps("(Get-CimInstance Win32_Processor).NumberOfCores")
        threads = ps("(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors")
        mhz = ps("(Get-CimInstance Win32_Processor).MaxClockSpeed")
        info['model'] = name.splitlines()[0] if name else platform.processor()
        info['cores'] = cores.splitlines()[0] if cores else ''
        info['threads'] = threads.splitlines()[0] if threads else ''
        info['max_mhz'] = mhz.splitlines()[0] if mhz else ''
    else:
        txt = run("lscpu")
        for line in txt.splitlines():
            if line.startswith('Model name:'):
                info['model'] = line.split(':', 1)[1].strip()
            elif line.startswith('CPU(s):') and 'threads' not in info:
                info['threads'] = line.split(':', 1)[1].strip()
            elif line.startswith('Core(s) per socket:'):
                info['cores'] = line.split(':', 1)[1].strip()
            elif 'CPU max MHz' in line:
                info['max_mhz'] = line.split(':', 1)[1].strip().split('.')[0]
    return info


def ram_gb():
    if platform.system() == 'Windows':
        v = ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
        return v.splitlines()[0] if v else ''
    try:
        import psutil
        return '%.1f' % (psutil.virtual_memory().total / 1024 ** 3)
    except Exception:
        return ''


def os_info():
    if platform.system() == 'Windows':
        cap = ps("(Get-CimInstance Win32_OperatingSystem).Caption")
        ver = ps("(Get-CimInstance Win32_OperatingSystem).Version")
        return '%s (build %s)' % (cap.splitlines()[0] if cap else 'Windows',
                                  ver.splitlines()[0] if ver else platform.version())
    return '%s %s' % (platform.system(), platform.release())


def compiler():
    if platform.system() == 'Windows':
        cl = run('cl 2>&1')
        for line in cl.splitlines():
            if 'Compiler Version' in line or 'Version' in line and 'Microsoft' in line:
                return line.strip()
        return 'MSVC (cl.exe not on PATH; open a Developer Command Prompt to capture version)'
    return run('gcc --version').splitlines()[0] if run('gcc --version') else ''


def libs():
    names = ['numpy', 'scipy', 'scikit-learn', 'sklearn', 'pandas', 'numba', 'llvmlite',
             'hnswlib', 'hdbscan', 'fast_hdbscan', 'Cython', 'matplotlib', 'torch', 'transformers']
    found = {}
    for n in names:
        try:
            mod = __import__('sklearn' if n == 'scikit-learn' else n)
            v = getattr(mod, '__version__', '')
            if v:
                found['scikit-learn' if n in ('sklearn', 'scikit-learn') else n] = v
        except Exception:
            pass
    return found


def main():
    c = cpu_info()
    r = ram_gb()
    o = os_info()
    L = libs()

    print('=' * 68)
    print('MACHINE SPECIFICATIONS')
    print('=' * 68)
    print('CPU        : %s' % c.get('model', 'unknown'))
    print('Cores      : %s physical / %s logical' % (c.get('cores', '?'), c.get('threads', '?')))
    if c.get('max_mhz'):
        try:
            print('Max clock  : %.2f GHz' % (float(c['max_mhz']) / 1000.0))
        except Exception:
            print('Max clock  : %s MHz' % c['max_mhz'])
    print('RAM        : %s GB' % r)
    print('OS         : %s' % o)
    print('Python     : %s (%s)' % (platform.python_version(), platform.architecture()[0]))
    print('Compiler   : %s' % compiler())
    print('-' * 68)
    print('LIBRARY VERSIONS')
    for k in sorted(L):
        print('  %-16s %s' % (k, L[k]))
    print('=' * 68)

    ghz = ''
    if c.get('max_mhz'):
        try:
            ghz = ' at up to %.2f\\,GHz' % (float(c['max_mhz']) / 1000.0)
        except Exception:
            pass
    core_txt = ''
    if c.get('cores') and c.get('threads'):
        core_txt = ' (%s cores, %s threads)' % (c['cores'], c['threads'])
    core_libs = ', '.join('%s~%s' % (k, L[k]) for k in
                          ['numpy', 'scikit-learn', 'numba', 'hnswlib'] if k in L)
    print('\nLATEX SENTENCE FOR SECTION IV-B (copy into main.tex):\n')
    print(('All experiments were carried out on a single workstation running %s, '
           'equipped with an %s%s%s and %s\\,GB of RAM. All pipelines were implemented '
           'in Python~%s; the exact Cover Tree and Bor\\r{u}vka components were compiled '
           'with MSVC using AVX2 vector instructions%s.') % (
              o, c.get('model', 'x86-64 CPU'), core_txt, ghz, r or '??',
              platform.python_version(),
              (', with ' + core_libs) if core_libs else ''))
    print()


if __name__ == '__main__':
    main()
