#!/usr/bin/env python3
"""
gui_flight.py -- GUI mixin: "✈ Démarrer vol" button for FlightPlayer.
Pick a trajectory CSV (t,fx,fy,fz,p,q,r), see the planner report (peak pose,
workspace clamp), confirm, fly.  Same preconditions as the auto-sequence.
Stop button / E-stop abort the flight and send the target back to HOME.
"""
from tkinter import messagebox, filedialog, simpledialog

from ui_theme import GREEN, RED
from flight_player import load_trajectory, plan_flight, report, FlightPlayer
import constants as C


class FlightMixin:
    flight = None

    def _toggle_flight(self):
        fl = self.flight
        if fl is not None and fl.is_alive():
            fl.stop()
            self.status_var.set("⏸  Vol interrompu — retour HOME…")
            return

        with self.state.lock:
            calib = self.state.calibration_done
            ff_on = self.state.config.ff_enabled
            estop = self.state.estop_requested
        if estop:
            messagebox.showwarning("E-stop", "Acquittez l'arrêt d'urgence d'abord."); return
        if not calib:
            messagebox.showwarning("Calibration requise", "Lancez la calibration avant le vol."); return
        if not ff_on:
            messagebox.showwarning("Feedforward requis", "Activez le feedforward (PID optionnel)."); return
        if self.ctrl.auto_seq_running:
            messagebox.showwarning("Séquence en cours", "Arrêtez la séquence auto d'abord."); return

        path = filedialog.askopenfilename(
            title="Trajectoire de vol (CSV: t,fx,fy,fz,p,q,r)",
            filetypes=[("CSV", "*.csv"), ("Tous", "*.*")])
        if not path:
            return
        self.status_var.set("Planification du vol…"); self.root.update_idletasks()
        try:
            # Read the live slider value immediately before planning.
            if hasattr(self, "axis_heading_var"):
                C.CUE_HEADING_OFFSET_DEG = float(self.axis_heading_var.get())
            plan = plan_flight(*load_trajectory(path))       # a few seconds, blocks the GUI
        except Exception as e:
            messagebox.showerror("Trajectoire invalide", str(e)); return
        if not messagebox.askokcancel("Lancer le vol ?",
                                      f"Cap des axes : {C.CUE_HEADING_OFFSET_DEG:.0f}°\n\n" +
                                      report(plan) +
                                      "\n\nPlateforme dégagée, main sur l'arrêt d'urgence."):
            self.status_var.set("Vol annulé"); return

        delay = simpledialog.askfloat("Délai avant départ",
                                      "Délai avant le départ [s] (temps d'aller à la plateforme / lancer la vidéo) :",
                                      initialvalue=30.0, minvalue=0.0, maxvalue=300.0, parent=self.root)
        if delay is None:
            self.status_var.set("Vol annulé"); return
        self.flight = FlightPlayer(
            self.state, plan, start_delay_s=delay,
            on_status=lambda m: self.root.after(0, lambda: self.status_var.set(m)))
        self.flight.start()
        self.flight_btn.config(text="⏹  Arrêter vol", fg=RED)
        self.root.after(500, self._poll_flight)

    def _poll_flight(self):
        if self.flight is not None and self.flight.is_alive():
            self.root.after(500, self._poll_flight)
        else:
            self.flight_btn.config(text="✈  Démarrer vol", fg=GREEN)