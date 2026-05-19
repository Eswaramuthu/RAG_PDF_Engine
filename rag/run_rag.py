import os
import subprocess
import sys


def ask_for_pdf_path():
    print("📄 Upload PDF to begin the RAG workflow")
    print("Enter the path to the PDF file you want to use.")
    while True:
        pdf_path = input("PDF path: ").strip()
        if not pdf_path:
            print("⚠️  Please enter a valid PDF path.")
            continue

        # Remove surrounding quotes if provided
        if (pdf_path.startswith('"') and pdf_path.endswith('"')) or (
                pdf_path.startswith("'") and pdf_path.endswith("'")):
            pdf_path = pdf_path[1:-1].strip()

        pdf_path = os.path.expanduser(pdf_path)
        if not os.path.isfile(pdf_path):
            print(f"❌ File not found: {pdf_path}")
            continue

        if not pdf_path.lower().endswith('.pdf'):
            confirm = input("This does not look like a PDF file. Continue anyway? [y/N]: ").strip().lower()
            if confirm not in ('y', 'yes'):
                continue

        return pdf_path


def ask_yes_no(prompt, default=False):
    while True:
        answer = input(prompt).strip().lower()
        if answer == '' and default is not None:
            return default
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False
        print("⚠️  Please answer with y or n.")


def run_python_script(script_name, args=None):
    if args is None:
        args = []
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    command = [sys.executable, script_path] + args
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"❌ Script failed: {script_name} (exit code {exc.returncode})")
        sys.exit(exc.returncode)


def main():
    first_upload = True
    while True:
        pdf_path = ask_for_pdf_path()
        print(f"\n🔧 Generating vectors for: {pdf_path}")

        args = ['--pdf', pdf_path]
        if not first_upload and os.path.exists(os.path.join(os.path.dirname(__file__), 'vectors.index')) and os.path.exists(os.path.join(os.path.dirname(__file__), 'chunks.pkl')):
            args.append('--append')

        run_python_script('pdf-vector.py', args)
        first_upload = False

        upload_more = ask_yes_no("\n📄 Upload another PDF? [y/N]: ", default=False)
        if not upload_more:
            break

    print("\n✅ Vector creation finished.")
    print("\n🧠 Launching the question-answering interface...")
    run_python_script('question-vector.py')


if __name__ == '__main__':
    main()
